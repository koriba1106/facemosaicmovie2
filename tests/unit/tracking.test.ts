import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import {
  MOSAIC_DEFAULTS,
  TRACKING_CONFIG,
  WHOLEBODY34_CLASSES,
} from '../../src/config/constants.ts';
import {
  applyMotionBlurExpansion,
  applyPrePostRollPadding,
  buildPerFrameMosaicMasks,
  extractUncertainMoments,
  interpolateTrackletGaps,
  manualOverrideToMosaicMask,
  runBidirectionalPostProcessing,
  smoothTrackletWithEnvelopeClamp,
  stitchAndConfirmTracklets,
  stitchTrackletsByScene,
  summarizeTracklet,
} from '../../src/cv/bidirectionalPost.ts';
import {
  ByteTrackTracker,
  computeDIoU,
  computeSmallHeadAssociationCost,
  linearAssignment,
  VfrNsaKalmanFilter,
} from '../../src/cv/byteTrack.ts';
import {
  bhattacharyyaDistance,
  CMC_LUMA_HEIGHT,
  CMC_LUMA_WIDTH,
  computeColorHistogram16,
  downsampleToLuma160x90,
  estimateCameraMotionAndSceneCut,
  warpBoxByAffine,
} from '../../src/cv/cmcOpticalFlow.ts';
import {
  computeBoxIoU,
  generateOverlapTiles2x2,
  isTileCandidateValid,
  mapTileBoxToGlobal,
  parseDeimv2Output,
  patchDeimv2ForGpu,
  synthesizeBodyPriors,
  weightedBoxesFusion,
} from '../../src/cv/deimv2Detector.ts';
import { selectRepresentativeTwoScenes } from '../../src/cv/sceneSelector.ts';
import type {
  Detection,
  FilmstripSample,
  ManualOverride,
  MosaicSettings,
  NormalizedBox,
  Tracklet,
  TrackObservation,
} from '../../src/types/domain.ts';

const DEFAULT_SETTINGS: MosaicSettings = {
  scalePct: MOSAIC_DEFAULTS.DEFAULT_SCALE_PCT,
  coarseness: MOSAIC_DEFAULTS.DEFAULT_COARSENESS,
  sizingMode: 'adaptive',
  fixedTilePx: 24,
  style: 'irreversible_mosaic',
  sensitivity: 'standard',
  enableSportsTiling: false,
  keepAudio: true,
  outputResolutionCap: 'original',
  trimToMaxDuration: true,
};

function makeSolidRgba(w: number, h: number, r: number, g: number, b: number): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const off = i * 4;
    buf[off] = r;
    buf[off + 1] = g;
    buf[off + 2] = b;
    buf[off + 3] = 255;
  }
  return buf;
}

/**
 * Generates a richly textured deterministic grayscale image evaluated at continuous
 * coordinates `(x - shiftX, y - shiftY)` so synthetic camera pans have exact subpixel truth.
 */
function makeSyntheticTexturedLuma(
  w: number,
  h: number,
  shiftX = 0,
  shiftY = 0,
  phaseOffset = 0,
): Uint8Array {
  const img = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const sy = y - shiftY;
    for (let x = 0; x < w; x++) {
      const sx = x - shiftX;
      // Multi-frequency checkerboard + sinusoidal blobs => crisp corners across full frame
      const v1 = Math.sin((sx + phaseOffset) * 0.27) * Math.cos((sy - phaseOffset) * 0.31);
      const v2 = Math.sin(sx * 0.63 + sy * 0.41 + phaseOffset * 2.1);
      const v3 = Math.cos(sx * 0.19 - sy * 0.57 + phaseOffset * 0.7);
      const grid = ((Math.floor((sx + 1000) / 14) + Math.floor((sy + 1000) / 14)) & 1) === 0 ? 0.35 : -0.35;
      const val = 128 + 52 * v1 + 36 * v2 + 28 * v3 + 45 * grid;
      img[y * w + x] = Math.max(0, Math.min(255, Math.round(val)));
    }
  }
  return img;
}

function makeHistogram(peakBin: number, secondaryBin?: number): Float32Array {
  const h = new Float32Array(16);
  if (secondaryBin === undefined) {
    h[peakBin] = 1.0;
  } else {
    h[peakBin] = 0.75;
    h[secondaryBin] = 0.25;
  }
  return h;
}

describe('DEIMv2-Wholebody34 Parser, 360-deg Head Fusion & Body Prior Rescue', () => {
  it('parses verified [1, N, 6] [x1, y1, x2, y2, score, classId] 640px output and fuses 360-deg heads + face + body_prior', () => {
    // 6 rows in verified deimv2_wholebody34_n.onnx format: [x1, y1, x2, y2, score, classId]
    const rows = new Float32Array([
      // Person 1: Class 7 (HEAD) + Class 12 (BACK) overlapping -> should merge into 1 head
      100, 60, 160, 120, 0.72, WHOLEBODY34_CLASSES.HEAD,
      102, 58, 162, 122, 0.85, WHOLEBODY34_CLASSES.BACK,
      // Person 1 body -> upper 28% already covered by head, should NOT emit body_prior
      80, 60, 180, 320, 0.90, WHOLEBODY34_CLASSES.BODY,
      // Person 2: pure oblique/side head detected ONLY as Class 10 (RIGHT_SIDE)
      320, 100, 384, 164, 0.68, WHOLEBODY34_CLASSES.RIGHT_SIDE,
      // Person 3: uncovered Class 16 (FACE) -> should be promoted & expanded to full head
      480, 200, 520, 240, 0.78, WHOLEBODY34_CLASSES.FACE,
      // Person 4: occluded/blurred head -> only Class 0 (BODY) detected -> must synthesize body_prior!
      200, 300, 300, 600, 0.88, WHOLEBODY34_CLASSES.BODY,
    ]);

    const dets = parseDeimv2Output(
      { output0: { data: rows, dims: [1, 6, 6] } },
      { inputWidth: 640, inputHeight: 640 },
    );

    // Expect exactly 4 detections: Person 1 (merged head), Person 2 (side head), Person 3 (expanded face), Person 4 (body_prior)
    expect(dets).toHaveLength(4);

    const heads = dets.filter((d) => d.source === 'head');
    const faces = dets.filter((d) => d.source === 'face');
    const priors = dets.filter((d) => d.source === 'body_prior');

    expect(heads).toHaveLength(2);
    expect(faces).toHaveLength(1);
    expect(priors).toHaveLength(1);

    // Person 1 fused head retains max confidence (0.85)
    expect(heads[0]!.conf).toBeCloseTo(0.85, 4);

    // Person 3 expanded face must be larger than raw face box (40/640 = 0.0625)
    const faceBox = faces[0]!;
    expect(faceBox.x2 - faceBox.x1).toBeGreaterThan(40 / 640);
    expect(faceBox.y1).toBeLessThan(200 / 640);

    // Person 4 body_prior sits in [27.5%..72.5%] width x [0..26%] height of body [200..300, 300..600]/640
    const prior = priors[0]!;
    expect(prior.conf).toBe(TRACKING_CONFIG.BODY_PRIOR_CONF);
    expect(prior.x1).toBeCloseTo((200 + 0.275 * 100) / 640, 4);
    expect(prior.x2).toBeCloseTo((200 + 0.725 * 100) / 640, 4);
    expect(prior.y1).toBeCloseTo(300 / 640, 4);
    expect(prior.y2).toBeCloseTo((300 + 0.26 * 300) / 640, 4);
  });

  it('auto-detects [classId, x1, y1, x2, y2, score] AND multi-output [labels, boxes, scores] layouts', () => {
    // Alt layout: [classId, x1, y1, x2, y2, score] in normalized coords
    const clsFirst = new Float32Array([
      WHOLEBODY34_CLASSES.BACK, 0.2, 0.1, 0.3, 0.25, 0.81,
    ]);
    const detsAlt = parseDeimv2Output(
      { dets: { data: clsFirst, dims: [1, 1, 6] } },
      { rowLayout: 'auto' },
    );
    expect(detsAlt).toHaveLength(1);
    expect(detsAlt[0]!.source).toBe('head');
    expect(detsAlt[0]!.x1).toBeCloseTo(0.2, 4);
    expect(detsAlt[0]!.conf).toBeCloseTo(0.81, 4);

    // Multi-output: [labels, boxes, scores]
    const detsMulti = parseDeimv2Output(
      {
        labels: { data: BigInt64Array.from([BigInt(WHOLEBODY34_CLASSES.HEAD), BigInt(WHOLEBODY34_CLASSES.BODY)]), dims: [1, 2] },
        boxes: { data: new Float32Array([64, 64, 128, 128, 320, 200, 420, 500]), dims: [1, 2, 4] },
        scores: { data: new Float32Array([0.91, 0.85]), dims: [1, 2] },
      },
      { inputWidth: 640, inputHeight: 640 },
    );
    expect(detsMulti).toHaveLength(2);
    expect(detsMulti.some((d) => d.source === 'head')).toBe(true);
    expect(detsMulti.some((d) => d.source === 'body_prior')).toBe(true);
  });

  it('synthesizes body_prior strictly when upper 28% has no head', () => {
    const body: NormalizedBox = { x1: 0.4, y1: 0.2, x2: 0.6, y2: 0.8 };
    // Head far away on left
    const farHead: Detection = { x1: 0.05, y1: 0.2, x2: 0.12, y2: 0.3, conf: 0.9, source: 'head' };
    const priors1 = synthesizeBodyPriors([farHead], [body]);
    expect(priors1).toHaveLength(1);
    expect(priors1[0]!.source).toBe('body_prior');

    // Head right inside upper 28% of body
    const matchedHead: Detection = { x1: 0.46, y1: 0.21, x2: 0.54, y2: 0.33, conf: 0.9, source: 'head' };
    const priors2 = synthesizeBodyPriors([matchedHead], [body]);
    expect(priors2).toHaveLength(0);
  });

  it('merges overlapping 2x2 ROI tile detections accurately via WBF', () => {
    const tiles = generateOverlapTiles2x2(0.15);
    expect(tiles).toHaveLength(4);
    expect(tiles[0]!.x2 - tiles[1]!.x1).toBeCloseTo(0.15, 5);

    // A small sports head sitting right in the center overlap zone [0.49, 0.49, 0.51, 0.51]
    const globalTruth: NormalizedBox = { x1: 0.49, y1: 0.49, x2: 0.51, y2: 0.51 };
    const allDets: Detection[] = [];

    for (let i = 0; i < tiles.length; i++) {
      const tile = tiles[i]!;
      const tw = tile.x2 - tile.x1;
      const th = tile.y2 - tile.y1;
      // Add slight per-tile jitter (+/- 0.001)
      const jitter = (i - 1.5) * 0.0005;
      const localDet: Detection = {
        x1: (globalTruth.x1 + jitter - tile.x1) / tw,
        y1: (globalTruth.y1 - jitter - tile.y1) / th,
        x2: (globalTruth.x2 + jitter - tile.x1) / tw,
        y2: (globalTruth.y2 - jitter - tile.y1) / th,
        conf: 0.75 + i * 0.03,
        source: 'head',
      };
      allDets.push(mapTileBoxToGlobal(localDet, tile));
    }

    const fused = weightedBoxesFusion(allDets, 0.55);
    expect(fused).toHaveLength(1);
    expect(computeBoxIoU(fused[0]!, globalTruth)).toBeGreaterThan(0.92);
    expect(fused[0]!.conf).toBeCloseTo(0.84, 4);
  });

  it('guards 2x2 tile candidates against giant (>40%) and inner-border-clipped artifacts', () => {
    const tiles = generateOverlapTiles2x2(0.15);
    const topLeft = tiles[0]!; // x1=0, y1=0, x2=0.575, y2=0.575
    const bottomRight = tiles[3]!; // x1=0.425, y1=0.425, x2=1, y2=1

    // Small valid head inside tile interior -> KEPT
    expect(isTileCandidateValid(topLeft, 0.25, 0.25, 0.35, 0.37)).toBe(true);
    // Valid head touching OUTER frame edge (x1=0 on topLeft, x2=1 on bottomRight) -> KEPT
    expect(isTileCandidateValid(topLeft, 0.005, 0.2, 0.1, 0.32)).toBe(true);
    expect(isTileCandidateValid(bottomRight, 0.88, 0.4, 0.995, 0.52)).toBe(true);

    // Giant cropped foreground (>40% tile width or height) -> REJECTED
    expect(isTileCandidateValid(topLeft, 0.1, 0.1, 0.55, 0.3)).toBe(false);
    expect(isTileCandidateValid(topLeft, 0.1, 0.1, 0.3, 0.55)).toBe(false);

    // Inner-border clipped boxes -> REJECTED
    expect(isTileCandidateValid(topLeft, 0.85, 0.3, 0.99, 0.42)).toBe(false); // touches right inner border (x2 < 1)
    expect(isTileCandidateValid(topLeft, 0.3, 0.85, 0.42, 0.99)).toBe(false); // touches bottom inner border (y2 < 1)
    expect(isTileCandidateValid(bottomRight, 0.01, 0.3, 0.12, 0.42)).toBe(false); // touches left inner border (x1 > 0)
    expect(isTileCandidateValid(bottomRight, 0.3, 0.01, 0.42, 0.12)).toBe(false); // touches top inner border (y1 > 0)
  });

  it('rejects extreme non-head aspect ratios (wall pipes / horizontal bars) in parseDeimv2Output', () => {
    const rows = new Float32Array([
      // Normal square-ish head (w=60, h=70, ratio=0.857) -> KEPT
      100, 100, 160, 170, 0.82, WHOLEBODY34_CLASSES.HEAD,
      // Narrow vertical wall pipe (w=12, h=120, ratio=0.10 < 0.35) -> REJECTED
      200, 100, 212, 220, 0.78, WHOLEBODY34_CLASSES.HEAD,
      // Wide horizontal bar (w=200, h=40, ratio=5.0 > 2.8) -> REJECTED
      300, 200, 500, 240, 0.75, WHOLEBODY34_CLASSES.FACE,
      // Tall narrow standing BODY (w=60, h=240, ratio=0.25) -> body_prior STILL ALLOWED
      450, 250, 510, 490, 0.86, WHOLEBODY34_CLASSES.BODY,
    ]);

    const dets = parseDeimv2Output(
      { output0: { data: rows, dims: [1, 4, 6] } },
      { inputWidth: 640, inputHeight: 640 },
    );

    expect(dets.filter((d) => d.source === 'head')).toHaveLength(1);
    expect(dets.filter((d) => d.source === 'face')).toHaveLength(0);
    expect(dets.filter((d) => d.source === 'body_prior')).toHaveLength(1);
  });

  it('patches real deimv2_wholebody34_n.onnx in-memory for WebGPU and preserves exact inference output', async () => {
    interface NodeFsPromises {
      readFile(path: URL): Promise<Uint8Array>;
    }
    const fsSpec = 'node:fs/promises';
    const fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsPromises;
    const modelUrl = new URL('../../public/assets/models/deimv2_wholebody34_n.onnx', import.meta.url);
    const origBytes = new Uint8Array(await fsMod.readFile(modelUrl));

    const patchedBytes = patchDeimv2ForGpu(origBytes);
    expect(patchedBytes.byteLength).toBeGreaterThan(origBytes.byteLength);
    // Idempotency: patching an already-patched graph is a no-op
    const doublePatched = patchDeimv2ForGpu(patchedBytes);
    expect(doublePatched.byteLength).toBe(patchedBytes.byteLength);

    // Run both original and patched models in onnxruntime-web WASM on identical deterministic input
    const inputData = new Float32Array(1 * 3 * 640 * 640);
    for (let i = 0; i < inputData.length; i += 97) {
      inputData[i] = ((i * 31) % 255) / 255;
    }

    const origSession = await ort.InferenceSession.create(origBytes, {
      executionProviders: ['wasm'],
    });
    const patchedSession = await ort.InferenceSession.create(patchedBytes, {
      executionProviders: ['wasm'],
    });

    try {
      const feedOrig = { images: new ort.Tensor('float32', inputData, [1, 3, 640, 640]) };
      const feedPatched = { images: new ort.Tensor('float32', inputData, [1, 3, 640, 640]) };
      const outOrig = await origSession.run(feedOrig);
      const outPatched = await patchedSession.run(feedPatched);

      const tOrig = outOrig['output0'] as ort.Tensor;
      const tPatched = outPatched['output0'] as ort.Tensor;
      expect(tPatched.dims).toEqual(tOrig.dims);

      const dOrig = tOrig.data as Float32Array;
      const dPatched = tPatched.data as Float32Array;
      expect(dPatched.length).toBe(dOrig.length);

      // Top detections must match within floating-point rounding (< 1e-4)
      let maxTopDiff = 0;
      for (let r = 0; r < 20; r++) {
        for (let c = 0; c < 6; c++) {
          const diff = Math.abs((dOrig[r * 6 + c] ?? 0) - (dPatched[r * 6 + c] ?? 0));
          if (diff > maxTopDiff) maxTopDiff = diff;
        }
      }
      expect(maxTopDiff).toBeLessThan(1e-4);

      const parsedOrig = parseDeimv2Output(
        { output0: { data: dOrig, dims: tOrig.dims } },
        { inputWidth: 640, inputHeight: 640 },
      );
      const parsedPatched = parseDeimv2Output(
        { output0: { data: dPatched, dims: tPatched.dims } },
        { inputWidth: 640, inputHeight: 640 },
      );
      expect(parsedPatched.length).toBe(parsedOrig.length);
      for (let i = 0; i < parsedOrig.length; i++) {
        expect(parsedPatched[i]!.source).toBe(parsedOrig[i]!.source);
        expect(parsedPatched[i]!.conf).toBeCloseTo(parsedOrig[i]!.conf, 4);
        expect(computeBoxIoU(parsedPatched[i]!, parsedOrig[i]!)).toBeGreaterThan(0.999);
      }

      tOrig.dispose();
      tPatched.dispose();
      feedOrig.images.dispose();
      feedPatched.images.dispose();
    } finally {
      await origSession.release();
      await patchedSession.release();
    }
  }, 30_000);
});

describe('CMC Optical Flow, Color Histograms & Scene Cut Detection', () => {
  it('downsamples RGBA to 160x90 luma and computes accurate HSV histogram Bhattacharyya distances', () => {
    const redRgba = makeSolidRgba(320, 180, 220, 20, 20);
    const blueRgba = makeSolidRgba(320, 180, 20, 40, 220);

    const lumaRed = downsampleToLuma160x90(redRgba, 320, 180);
    expect(lumaRed.length).toBe(CMC_LUMA_WIDTH * CMC_LUMA_HEIGHT);
    // BT.601 luma for (220, 20, 20) ~ 79
    expect(lumaRed[5000]!).toBeGreaterThan(65);
    expect(lumaRed[5000]!).toBeLessThan(95);

    const hRed1 = computeColorHistogram16(redRgba, 320, 180);
    const hRed2 = computeColorHistogram16(redRgba, 320, 180);
    const hBlue = computeColorHistogram16(blueRgba, 320, 180);

    expect(bhattacharyyaDistance(hRed1, hRed2)).toBeLessThan(1e-5);
    expect(bhattacharyyaDistance(hRed1, hBlue)).toBeGreaterThan(0.9);
  });

  it('recovers synthetic camera pan affine accurately while ignoring foreground excludeBoxes', () => {
    const w = CMC_LUMA_WIDTH;
    const h = CMC_LUMA_HEIGHT;
    const shiftPxX = 6; // +0.0375 normalized
    const shiftPxY = -3; // -0.0333 normalized

    const prev = makeSyntheticTexturedLuma(w, h, 0, 0);
    const curr = makeSyntheticTexturedLuma(w, h, shiftPxX, shiftPxY);

    // Inject a moving bright distractor inside excludeBox in curr
    const excludeBox: NormalizedBox = { x1: 0.4, y1: 0.35, x2: 0.6, y2: 0.65 };
    for (let y = Math.floor(0.35 * h); y < Math.ceil(0.65 * h); y++) {
      for (let x = Math.floor(0.4 * w); x < Math.ceil(0.6 * w); x++) {
        curr[y * w + x] = 250;
      }
    }

    const hist = makeHistogram(2, 13);
    const res = estimateCameraMotionAndSceneCut(prev, curr, hist, hist, w, h, [excludeBox]);

    expect(res.isSceneCut).toBe(false);
    expect(res.inlierRatio).toBeGreaterThan(0.5);

    const expectedTx = shiftPxX / w;
    const expectedTy = shiftPxY / h;
    expect(res.matrix[0]!).toBeCloseTo(1.0, 1);
    expect(res.matrix[4]!).toBeCloseTo(1.0, 1);
    expect(res.matrix[2]!).toBeCloseTo(expectedTx, 2);
    expect(res.matrix[5]!).toBeCloseTo(expectedTy, 2);

    const warped = warpBoxByAffine({ cx: 0.3, cy: 0.5, w: 0.06, h: 0.08 }, res.matrix);
    expect(warped.cx).toBeCloseTo(0.3 + expectedTx, 2);
    expect(warped.cy).toBeCloseTo(0.5 + expectedTy, 2);
  });

  it('detects hard scene cuts cleanly via histogram distance, luma MAE & flow breakdown', () => {
    const w = CMC_LUMA_WIDTH;
    const h = CMC_LUMA_HEIGHT;
    const prev = makeSyntheticTexturedLuma(w, h, 0, 0, 0.0);
    const curr = makeSyntheticTexturedLuma(w, h, 0, 0, 4.7);
    // Invert brightness for harsh scene cut
    for (let i = 0; i < curr.length; i++) {
      curr[i] = 255 - (curr[i] ?? 0);
    }

    const prevHist = makeHistogram(1);
    const currHist = makeHistogram(7);
    const res = estimateCameraMotionAndSceneCut(prev, curr, prevHist, currHist, w, h);

    expect(res.isSceneCut).toBe(true);
    // On scene cut, affine resets cleanly to identity
    expect(Array.from(res.matrix)).toEqual([1, 0, 0, 0, 1, 0]);
  });
});

describe('VFR 8D NSA-Kalman Filter, Hungarian Assignment & 2-Stage ByteTrack', () => {
  it('solves rectangular linear assignment optimally with maxCost gating', () => {
    const costMatrix = [
      [0.1, 0.8, 0.9],
      [0.2, 0.15, 0.95],
    ];
    const res = linearAssignment(costMatrix, 0.5);
    expect(res.matches).toEqual([
      [0, 0],
      [1, 1],
    ]);
    expect(res.unmatchedRows).toEqual([]);
    expect(res.unmatchedCols).toEqual([2]);

    // When all edges for row 1 exceed maxCost, row 1 must stay unmatched without hurting row 0
    const gated = linearAssignment(
      [
        [0.2, 0.9],
        [0.8, 0.95],
      ],
      0.5,
    );
    expect(gated.matches).toEqual([[0, 0]]);
    expect(gated.unmatchedRows).toEqual([1]);
    expect(gated.unmatchedCols).toEqual([1]);
  });

  it('tracks fast sports velocity accurately across variable VFR frame deltas and adapts NSA noise', () => {
    // True constant velocity: vx = 0.65 norm/sec, vy = -0.15 norm/sec
    const vxTrue = 0.65;
    const vyTrue = -0.15;
    const wBox = 0.035;
    const hBox = 0.045;

    // Variable frame intervals (60fps, 30fps, 12fps drop, 45fps, ...)
    const dts = [0.0167, 0.0333, 0.0833, 0.0222, 0.05, 0.0167, 0.0667, 0.0333, 0.04, 0.025];
    let t = 0;
    const kf = new VfrNsaKalmanFilter({ cx: 0.1, cy: 0.6, w: wBox, h: hBox });

    for (const dt of dts) {
      t += dt;
      kf.predict(dt);
      kf.update(
        {
          cx: 0.1 + vxTrue * t,
          cy: 0.6 + vyTrue * t,
          w: wBox,
          h: hBox,
        },
        0.9,
      );
    }

    const vel = kf.getVelocity();
    expect(vel.vx).toBeCloseTo(vxTrue, 1);
    expect(vel.vy).toBeCloseTo(vyTrue, 1);

    // Predict across a large 100ms VFR drop
    kf.predict(0.1);
    const pred = kf.getBox();
    expect(pred.cx).toBeCloseTo(0.1 + vxTrue * (t + 0.1), 2);
    expect(pred.cy).toBeCloseTo(0.6 + vyTrue * (t + 0.1), 2);

    // Verify NSA noise scaling: high-conf outlier moves estimate far more than low-conf outlier
    const kfHigh = new VfrNsaKalmanFilter({ cx: 0.5, cy: 0.5, w: 0.05, h: 0.05 });
    const kfLow = new VfrNsaKalmanFilter({ cx: 0.5, cy: 0.5, w: 0.05, h: 0.05 });
    kfHigh.predict(0.033);
    kfLow.predict(0.033);
    kfHigh.update({ cx: 0.55, cy: 0.5, w: 0.05, h: 0.05 }, 0.95);
    kfLow.update({ cx: 0.55, cy: 0.5, w: 0.05, h: 0.05 }, 0.15);
    expect(kfHigh.getBox().cx).toBeGreaterThan(kfLow.getBox().cx);
  });

  it('computes fast small-head DIoU + center distance cost smoothly even without box overlap', () => {
    const b1: NormalizedBox = { x1: 0.4, y1: 0.4, x2: 0.44, y2: 0.44 };
    const bSame: NormalizedBox = { x1: 0.4, y1: 0.4, x2: 0.44, y2: 0.44 };
    const bNearNonOverlap: NormalizedBox = { x1: 0.45, y1: 0.4, x2: 0.49, y2: 0.44 };
    const bFar: NormalizedBox = { x1: 0.8, y1: 0.8, x2: 0.84, y2: 0.84 };

    expect(computeDIoU(b1, bSame)).toBeCloseTo(1, 5);
    expect(computeSmallHeadAssociationCost(b1, bSame)).toBeCloseTo(0, 5);

    const nearCost = computeSmallHeadAssociationCost(b1, bNearNonOverlap);
    const farCost = computeSmallHeadAssociationCost(b1, bFar);
    expect(nearCost).toBeLessThan(1.05);
    expect(farCost).toBeGreaterThan(nearCost + 0.35);
  });

  it('performs 2-stage ByteTrack association (low_conf/body_prior rescue), coasting, and scene-cut reset', () => {
    const tracker = new ByteTrackTracker({ sensitivity: 'standard' });
    const histPerson = makeHistogram(3, 14);

    // Frames 0..3: high-confidence tracking moving right
    let trackId = -1;
    for (let f = 0; f < 4; f++) {
      const cx = 0.2 + f * 0.03;
      const updates = tracker.update(f, f * 33_333, [
        {
          x1: cx - 0.025,
          y1: 0.45,
          x2: cx + 0.025,
          y2: 0.53,
          conf: 0.85,
          source: 'head',
          colorHist: histPerson,
        },
      ]);
      expect(updates).toHaveLength(1);
      if (f === 0) trackId = updates[0]!.trackId;
      else expect(updates[0]!.trackId).toBe(trackId);
    }

    // Frame 4: Stage 2 rescue via low-conf body_prior during motion blur!
    const stage2Updates = tracker.update(4, 4 * 33_333, [
      {
        x1: 0.32 - 0.025,
        y1: 0.45,
        x2: 0.32 + 0.025,
        y2: 0.53,
        conf: TRACKING_CONFIG.BODY_PRIOR_CONF,
        source: 'body_prior',
      },
    ]);
    expect(stage2Updates).toHaveLength(1);
    expect(stage2Updates[0]!.trackId).toBe(trackId);
    expect(stage2Updates[0]!.source).toBe('body_prior');

    // Frame 5 & 6: full occlusion (0 detections) -> track coasts
    expect(tracker.update(5, 5 * 33_333, [])).toHaveLength(0);
    expect(tracker.update(6, 6 * 33_333, [])).toHaveLength(0);

    // Frame 7: reappears at predicted position -> re-acquired with SAME trackId!
    const reacquired = tracker.update(7, 7 * 33_333, [
      {
        x1: 0.41 - 0.025,
        y1: 0.45,
        x2: 0.41 + 0.025,
        y2: 0.53,
        conf: 0.88,
        source: 'head',
        colorHist: histPerson,
      },
    ]);
    expect(reacquired).toHaveLength(1);
    expect(reacquired[0]!.trackId).toBe(trackId);

    // Frame 8: Hard scene cut -> MUST immediately reset track and assign new trackId & sceneId = 1!
    const afterCut = tracker.update(
      8,
      8 * 33_333,
      [
        {
          x1: 0.44 - 0.025,
          y1: 0.45,
          x2: 0.44 + 0.025,
          y2: 0.53,
          conf: 0.9,
          source: 'head',
        },
      ],
      {
        matrix: new Float32Array([1, 0, 0, 0, 1, 0]),
        inlierRatio: 0,
        isSceneCut: true,
      },
    );
    expect(afterCut).toHaveLength(1);
    expect(afterCut[0]!.trackId).not.toBe(trackId);
    expect(afterCut[0]!.sceneId).toBe(1);

    const tracklets = tracker.finalize();
    expect(tracklets).toHaveLength(2);
    expect(tracklets[0]!.sceneId).toBe(0);
    expect(tracklets[1]!.sceneId).toBe(1);
  });
});

describe('Bidirectional Post-Processing: Stitching, Hermite Interpolation, Pre/Post-Roll & Envelope Clamp', () => {
  it('stitches split tracklets within same sceneId using kinematics + color, and NEVER bridges across scene cuts', () => {
    const histSame = makeHistogram(4, 13);
    const histDifferent = makeHistogram(10);

    const makeObs = (f: number, cx: number, vx: number): TrackObservation => ({
      frameIndex: f,
      ptsUs: f * 33_333,
      cx,
      cy: 0.5,
      w: 0.06,
      h: 0.08,
      vx,
      vy: 0,
      conf: 0.85,
      source: 'detected',
    });

    // Scene 0: Track 1 (frames 0..2) and Track 2 (frames 8..10, gap = 200ms <= 500ms) with matching motion & color
    const t1: Tracklet = {
      id: 1,
      sceneId: 0,
      avgColorHist: histSame,
      observations: [makeObs(0, 0.2, 0.3), makeObs(1, 0.21, 0.3), makeObs(2, 0.22, 0.3)],
    };
    const t2: Tracklet = {
      id: 2,
      sceneId: 0,
      avgColorHist: histSame,
      observations: [makeObs(8, 0.28, 0.3), makeObs(9, 0.29, 0.3), makeObs(10, 0.3, 0.3)],
    };
    // Scene 0: Track 3 with completely different color histogram -> must NOT stitch with Track 2
    const t3DiffColor: Tracklet = {
      id: 3,
      sceneId: 0,
      avgColorHist: histDifferent,
      observations: [makeObs(14, 0.34, 0.3), makeObs(15, 0.35, 0.3)],
    };
    // Scene 1: Track 4 immediately after scene cut at identical position & color -> must NEVER stitch across sceneId!
    const t4NextScene: Tracklet = {
      id: 4,
      sceneId: 1,
      avgColorHist: histSame,
      observations: [makeObs(12, 0.32, 0.3), makeObs(13, 0.33, 0.3)],
    };

    const stitched = stitchTrackletsByScene([t1, t2, t3DiffColor, t4NextScene]);
    // t1 + t2 merged => 3 tracklets total (merged 1+2, t3DiffColor, t4NextScene)
    expect(stitched).toHaveLength(3);
    const merged = stitched.find((t) => t.id === 1)!;
    expect(merged.observations.map((o) => o.frameIndex)).toEqual([0, 1, 2, 8, 9, 10]);
    expect(stitched.some((t) => t.sceneId === 1 && t.observations[0]!.frameIndex === 12)).toBe(true);
  });

  it('fills interior gaps via Cubic Hermite interpolation with exact uncertainty expansion formula', () => {
    const timestamps = Array.from({ length: 15 }, (_, f) => f * 33_333);
    const tracklet: Tracklet = {
      id: 1,
      sceneId: 0,
      observations: [
        {
          frameIndex: 2,
          ptsUs: timestamps[2]!,
          cx: 0.2,
          cy: 0.5,
          w: 0.06,
          h: 0.08,
          vx: 0.6,
          vy: 0,
          conf: 0.9,
          source: 'detected',
        },
        {
          frameIndex: 10,
          ptsUs: timestamps[10]!,
          cx: 0.36,
          cy: 0.5,
          w: 0.06,
          h: 0.08,
          vx: 0.6,
          vy: 0,
          conf: 0.9,
          source: 'detected',
        },
      ],
    };

    const filled = interpolateTrackletGaps(tracklet, timestamps);
    expect(filled.observations).toHaveLength(9); // frames 2..10 inclusive

    // Midpoint frame 6 has distFromObserved = min(4, 4) = 4 => expansion = min(1.45, 1 + 0.05 * 4) = 1.20
    const mid = filled.observations.find((o) => o.frameIndex === 6)!;
    expect(mid.source).toBe('interpolated');
    expect(mid.cx).toBeCloseTo(0.28, 3);
    expect(mid.w).toBeCloseTo(0.06 * 1.2, 5);
    expect(mid.h).toBeCloseTo(0.08 * 1.2, 5);
  });

  it('applies anisotropic motion-blur expansion proportional to |vx| and |vy|', () => {
    const obs: TrackObservation = {
      frameIndex: 0,
      ptsUs: 0,
      cx: 0.5,
      cy: 0.5,
      w: 0.05,
      h: 0.06,
      vx: 0.8,
      vy: 0.0,
      conf: 0.9,
      source: 'detected',
    };
    const expanded = applyMotionBlurExpansion(obs, 0.025);
    expect(expanded.w).toBeCloseTo(0.05 + 0.025 * 0.8, 6);
    expect(expanded.h).toBeCloseTo(0.06, 6);
  });

  it('applies 150ms pre-roll and 200ms post-roll strictly clamped to scene boundaries', () => {
    // 30fps => 33.33ms per frame => pre-roll 150ms = 4 frames, post-roll 200ms = 6 frames
    const timestamps = Array.from({ length: 40 }, (_, f) => Math.round((f * 1_000_000) / 30));
    const tracklet: Tracklet = {
      id: 1,
      sceneId: 1,
      observations: [
        {
          frameIndex: 12,
          ptsUs: timestamps[12]!,
          cx: 0.5,
          cy: 0.5,
          w: 0.08,
          h: 0.1,
          vx: 0,
          vy: 0,
          conf: 0.9,
          source: 'detected',
        },
        {
          frameIndex: 15,
          ptsUs: timestamps[15]!,
          cx: 0.5,
          cy: 0.5,
          w: 0.08,
          h: 0.1,
          vx: 0,
          vy: 0,
          conf: 0.9,
          source: 'detected',
        },
      ],
    };

    // Scene 1 starts at frame 10 and ends at frame 25 => pre-roll must clamp at frame 10 (only 2 pre frames, NOT frame 8!)
    const padded = applyPrePostRollPadding(tracklet, { startFrame: 10, endFrame: 25 }, timestamps);
    const frameIndices = padded.observations.map((o) => o.frameIndex);

    expect(frameIndices[0]).toBe(10); // Strictly clamped to scene startFrame!
    expect(frameIndices[frameIndices.length - 1]).toBe(21); // 15 + 6 frames (200ms)
    expect(padded.observations[0]!.source).toBe('padded');
    expect(padded.observations[padded.observations.length - 1]!.source).toBe('padded');
  });

  it('enforces the One-Euro Envelope Clamp invariant on sudden zig-zag sports turns', () => {
    const observations: TrackObservation[] = [];
    for (let f = 0; f < 25; f++) {
      // Sharp abrupt direction reversals simulating a sudden head whip / turn
      const cx = f < 8 ? 0.3 : f < 16 ? 0.45 : 0.25;
      const cy = f % 2 === 0 ? 0.4 : 0.48;
      observations.push({
        frameIndex: f,
        ptsUs: f * 33_333,
        cx,
        cy,
        w: 0.06,
        h: 0.08,
        vx: 0,
        vy: 0,
        conf: 0.9,
        source: 'detected',
      });
    }

    const original: Tracklet = { id: 1, sceneId: 0, observations };
    const smoothed = smoothTrackletWithEnvelopeClamp(original);
    expect(smoothed.observations).toHaveLength(observations.length);

    for (let i = 0; i < observations.length; i++) {
      const orig = observations[i]!;
      const sm = smoothed.observations[i]!;

      const origX1 = Math.max(0, orig.cx - 0.5 * orig.w);
      const origY1 = Math.max(0, orig.cy - 0.5 * orig.h);
      const origX2 = Math.min(1, orig.cx + 0.5 * orig.w);
      const origY2 = Math.min(1, orig.cy + 0.5 * orig.h);

      const smX1 = sm.cx - 0.5 * sm.w;
      const smY1 = sm.cy - 0.5 * sm.h;
      const smX2 = sm.cx + 0.5 * sm.w;
      const smY2 = sm.cy + 0.5 * sm.h;

      // Strict mathematical containment invariant (zero face leak from filter lag!)
      expect(smX1).toBeLessThanOrEqual(origX1 + 1e-6);
      expect(smY1).toBeLessThanOrEqual(origY1 + 1e-6);
      expect(smX2).toBeGreaterThanOrEqual(origX2 - 1e-6);
      expect(smY2).toBeGreaterThanOrEqual(origY2 - 1e-6);
    }
  });

  it('builds anatomical MosaicMaskItems, applies manual add/exclude overrides, and extracts uncertain moments', () => {
    const timestamps = Array.from({ length: 10 }, (_, f) => f * 100_000); // 10fps (0.1s step)
    const sceneIds = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    const tracklets: Tracklet[] = [
      {
        id: 1,
        sceneId: 0,
        observations: [
          { frameIndex: 1, ptsUs: timestamps[1]!, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
          { frameIndex: 2, ptsUs: timestamps[2]!, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1, vx: 0, vy: 0, conf: 0.2, source: 'body_prior' },
        ],
      },
      {
        id: 2,
        sceneId: 1,
        observations: [
          { frameIndex: 5, ptsUs: timestamps[5]!, cx: 0.25, cy: 0.5, w: 0.08, h: 0.08, vx: 0, vy: 0, conf: 0.3, source: 'detected' },
          { frameIndex: 6, ptsUs: timestamps[6]!, cx: 0.25, cy: 0.5, w: 0.08, h: 0.08, vx: 0, vy: 0, conf: 0.55, source: 'detected' },
          { frameIndex: 7, ptsUs: timestamps[7]!, cx: 0.25, cy: 0.5, w: 0.08, h: 0.08, vx: 0, vy: 0, conf: 0.55, source: 'detected' },
        ],
      },
    ];

    const overrides: ManualOverride[] = [
      {
        id: 'ov-exclude',
        action: 'exclude',
        startSec: 0.05,
        endSec: 0.15,
        box: { x1: 0.4, y1: 0.4, x2: 0.6, y2: 0.6 },
      },
      {
        id: 'ov-add',
        action: 'add',
        startSec: 0.7,
        endSec: 0.9,
        box: { x1: 0.7, y1: 0.3, x2: 0.8, y2: 0.45 },
      },
    ];

    const result = runBidirectionalPostProcessing({
      tracklets,
      frameTimestampsUs: timestamps,
      frameSceneIds: sceneIds,
      sceneCutFrames: [5],
      settings: { ...DEFAULT_SETTINGS, scalePct: 100 },
      manualOverrides: overrides,
    });

    // Frame 1 (0.1s) was excluded by ov-exclude
    expect(result.masksByFrame.get(1) ?? []).toHaveLength(0);

    // Frame 2 (0.2s) has base anatomical padding at scalePct=100: rx = 0.5 * 0.1 * (1 + 2*0.2) = 0.07
    const f2Masks = result.masksByFrame.get(2) ?? [];
    expect(f2Masks).toHaveLength(1);
    expect(f2Masks[0]!.rx).toBeGreaterThanOrEqual(0.069);
    expect(f2Masks[0]!.ry).toBeGreaterThanOrEqual(0.072);

    // Frame 8 (0.8s) has manual add override with consistent 1.06x outward margin
    const f8Masks = result.masksByFrame.get(8) ?? [];
    const manualMask = f8Masks.find((m) => m.source === 'manual');
    expect(manualMask).toBeDefined();
    const expectedManual = manualOverrideToMosaicMask(overrides[1]!, -1);
    expect(manualMask!.cx).toBeCloseTo(expectedManual.cx, 6);
    expect(manualMask!.cy).toBeCloseTo(expectedManual.cy, 6);
    expect(manualMask!.rx).toBeCloseTo(0.5 * 0.1 * 1.06, 6);
    expect(manualMask!.ry).toBeCloseTo(0.5 * 0.15 * 1.06, 6);
    expect(manualMask!.baseHeadW).toBeCloseTo(0.1, 6);

    // Uncertain moments capture body_prior_only, scene_cut, and low_confidence
    const reasons = new Set(result.uncertainMoments.map((u) => u.reason));
    expect(reasons.has('body_prior_only')).toBe(true);
    expect(reasons.has('scene_cut')).toBe(true);
    expect(reasons.has('low_confidence')).toBe(true);

    // Direct buildPerFrameMosaicMasks unit check for exact scalePct scaling
    const directMasks = buildPerFrameMosaicMasks(
      [
        {
          id: 9,
          sceneId: 0,
          observations: [
            { frameIndex: 0, ptsUs: 0, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
          ],
        },
      ],
      { ...DEFAULT_SETTINGS, scalePct: 150 },
      [0],
    );
    const m0 = directMasks.get(0)![0]!;
    // At 150% scale: rx = 0.1 * (0.5 + 0.2) * 1.5 = 0.105; ry = 0.1 * 0.5 * (1 + 0.25 + 0.20) * 1.5 = 0.10875
    expect(m0.rx).toBeCloseTo(0.105, 5);
    expect(m0.ry).toBeCloseTo(0.10875, 5);
    expect(m0.baseHeadW).toBeCloseTo(0.1, 5);

    const directUncertain = extractUncertainMoments(tracklets, timestamps, [5], 'standard');
    expect(directUncertain.length).toBeGreaterThanOrEqual(2);
  });

  it('applies stitchAndConfirmTracklets confirmation gate and summarizes suspicious flags cleanly', () => {
    const mkObs = (
      f: number,
      cx: number,
      conf: number,
      source: TrackObservation['source'] = 'detected',
      w = 0.06,
    ): TrackObservation => ({
      frameIndex: f,
      ptsUs: f * 33_333,
      cx,
      cy: 0.5,
      w,
      h: 0.08,
      vx: 0,
      vy: 0,
      conf,
      source,
    });

    // 1. Flickering climbing-hold false positive: 4 hits, meanConf = 0.25 (< 0.40), peakConf = 0.30 (< 0.85) -> DROPPED
    const climbingHold: Tracklet = {
      id: 10,
      sceneId: 0,
      observations: [mkObs(0, 0.1, 0.22), mkObs(1, 0.1, 0.24), mkObs(2, 0.1, 0.3), mkObs(3, 0.1, 0.24)],
    };
    // 2. Real multi-frame head: 6 hits, meanConf = 0.72 -> KEPT, not suspicious
    const realHead: Tracklet = {
      id: 11,
      sceneId: 0,
      observations: [0, 1, 2, 3, 4, 5].map((f) => mkObs(f, 0.5, 0.72)),
    };
    // 3. 1-frame high-peak cameo: 1 hit, peakConf = 0.91 (>= 0.85) -> KEPT (privacy-first)
    const cameoHead: Tracklet = {
      id: 12,
      sceneId: 0,
      observations: [mkObs(10, 0.8, 0.91)],
    };
    // 4. Body-prior-only track -> flags '体の推定のみ'
    const bodyOnlySummary = summarizeTracklet({
      id: 13,
      sceneId: 0,
      observations: [0, 1, 2].map((f) => mkObs(f, 0.4, 0.2, 'body_prior', 0.5)),
    });
    expect(bodyOnlySummary.suspicious).toBe(true);
    expect(bodyOnlySummary.flags).toContain('体の推定のみ');
    expect(bodyOnlySummary.flags).toContain('巨大な枠');
    expect(bodyOnlySummary.flags).toContain('短時間');
    expect(bodyOnlySummary.flags).toContain('信頼度が低い');

    const { confirmed, dropped } = stitchAndConfirmTracklets([climbingHold, realHead, cameoHead]);
    expect(confirmed.map((t) => t.id)).toEqual([11, 12]);
    expect(dropped.map((d) => d.trackId)).toEqual([10]);
    expect(summarizeTracklet(realHead).suspicious).toBe(false);
  });

  it('excludes a moving track across ALL frames when followTrack: true override matches at one timestamp', () => {
    const timestamps = Array.from({ length: 12 }, (_, f) => f * 100_000); // 0.0s .. 1.1s
    const movingTrack: Tracklet = {
      id: 21,
      sceneId: 0,
      observations: timestamps.map((ptsUs, f) => ({
        frameIndex: f,
        ptsUs,
        cx: 0.15 + f * 0.06, // moves from x=0.15 to x=0.81
        cy: 0.5,
        w: 0.06,
        h: 0.08,
        vx: 0.6,
        vy: 0,
        conf: 0.88,
        source: 'detected',
      })),
    };
    const bystanderTrack: Tracklet = {
      id: 22,
      sceneId: 0,
      observations: timestamps.map((ptsUs, f) => ({
        frameIndex: f,
        ptsUs,
        cx: 0.85,
        cy: 0.2,
        w: 0.06,
        h: 0.08,
        vx: 0,
        vy: 0,
        conf: 0.88,
        source: 'detected',
      })),
    };

    // User clicks exclude at t=0.2s (frame 2, cx=0.27) with followTrack: true
    const followOverride: ManualOverride = {
      id: 'ov-follow',
      action: 'exclude',
      startSec: 0.15,
      endSec: 0.25,
      box: { x1: 0.22, y1: 0.44, x2: 0.32, y2: 0.56 },
      followTrack: true,
    };

    const res = runBidirectionalPostProcessing({
      tracklets: [movingTrack, bystanderTrack],
      frameTimestampsUs: timestamps,
      settings: DEFAULT_SETTINGS,
      manualOverrides: [followOverride],
    });

    // Moving track 21 must be completely removed across ALL frames (including f=0 and f=11!)
    expect(res.stitchedTracklets.map((t) => t.id)).toEqual([22]);
    expect(res.droppedTracklets.map((d) => d.trackId)).toEqual([21]);
    for (let f = 0; f < timestamps.length; f++) {
      const masks = res.masksByFrame.get(f) ?? [];
      expect(masks.every((m) => m.trackId === 22)).toBe(true);
    }

    // Also verify prepared + excludedTrackIds filters Track Review exclusions directly
    const reviewFiltered = runBidirectionalPostProcessing({
      tracklets: [movingTrack, bystanderTrack],
      frameTimestampsUs: timestamps,
      settings: DEFAULT_SETTINGS,
      prepared: true,
      excludedTrackIds: new Set([22]),
    });
    expect(reviewFiltered.stitchedTracklets.map((t) => t.id)).toEqual([21]);
  });

  it('caps One-Euro whip-pan jumps, 1.45x containment, and 0.5x velocity blur to prevent giant ovals', () => {
    // Abrupt whip-pan jump from cx=0.15 to cx=0.75 across consecutive frames
    const whipTrack: Tracklet = {
      id: 30,
      sceneId: 0,
      observations: [
        { frameIndex: 0, ptsUs: 0, cx: 0.15, cy: 0.5, w: 0.06, h: 0.08, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
        { frameIndex: 1, ptsUs: 33_333, cx: 0.15, cy: 0.5, w: 0.06, h: 0.08, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
        { frameIndex: 2, ptsUs: 66_666, cx: 0.75, cy: 0.5, w: 0.06, h: 0.08, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
        { frameIndex: 3, ptsUs: 100_000, cx: 0.78, cy: 0.5, w: 0.06, h: 0.08, vx: 0, vy: 0, conf: 0.9, source: 'detected' },
      ],
    };

    const smoothed = smoothTrackletWithEnvelopeClamp(whipTrack);
    for (let i = 0; i < whipTrack.observations.length; i++) {
      const orig = whipTrack.observations[i]!;
      const sm = smoothed.observations[i]!;
      // Jump snap & 1.45x cap must prevent a 0.66-wide giant oval on frame 2!
      expect(sm.w).toBeLessThanOrEqual(orig.w * TRACKING_CONFIG.ONE_EURO_MAX_CONTAINMENT_MULTIPLIER + 1e-6);
      expect(sm.h).toBeLessThanOrEqual(orig.h * TRACKING_CONFIG.ONE_EURO_MAX_CONTAINMENT_MULTIPLIER + 1e-6);
      // Strict containment invariant still holds!
      expect(sm.cx - 0.5 * sm.w).toBeLessThanOrEqual(orig.cx - 0.5 * orig.w + 1e-6);
      expect(sm.cx + 0.5 * sm.w).toBeGreaterThanOrEqual(orig.cx + 0.5 * orig.w - 1e-6);
    }

    // Extreme outlier velocity must be capped at 0.5x box width/height
    const extremeVelObs: TrackObservation = {
      frameIndex: 0,
      ptsUs: 0,
      cx: 0.5,
      cy: 0.5,
      w: 0.06,
      h: 0.08,
      vx: 20.0,
      vy: -20.0,
      conf: 0.9,
      source: 'detected',
    };
    const blurCapped = applyMotionBlurExpansion(extremeVelObs, 0.025);
    expect(blurCapped.w).toBeCloseTo(0.06 * 1.5, 6);
    expect(blurCapped.h).toBeCloseTo(0.08 * 1.5, 6);
  });
});

describe('2-Scene Representative Auto-Selector', () => {
  function makeSample(
    timeSec: number,
    detections: Detection[],
  ): FilmstripSample {
    const maxHeadRatio = detections.reduce((mx, d) => Math.max(mx, d.x2 - d.x1), 0);
    return {
      timeSec,
      thumbnailUrl: `thumb-${timeSec}`,
      headCount: detections.length,
      maxHeadRatio,
      detections,
    };
  }

  it('picks close-up worst-case Scene 1 and temporally separated multi-person/distant Scene 2', () => {
    const durationSec = 40;
    const samples: FilmstripSample[] = [
      // t=2s: medium single face
      makeSample(2, [{ x1: 0.4, y1: 0.3, x2: 0.52, y2: 0.46, conf: 0.85, source: 'face' }]),
      // t=10s: HUGE close-up high-confidence head => MUST win Scene 1!
      makeSample(10, [{ x1: 0.3, y1: 0.2, x2: 0.62, y2: 0.62, conf: 0.94, source: 'head' }]),
      // t=12s: multi-person but TOO CLOSE to Scene 1 (< max(0.15*40=6, 3) = 6s away!) => must be excluded for Scene 2
      makeSample(12, [
        { x1: 0.1, y1: 0.4, x2: 0.14, y2: 0.46, conf: 0.8, source: 'head' },
        { x1: 0.5, y1: 0.4, x2: 0.54, y2: 0.46, conf: 0.8, source: 'head' },
        { x1: 0.8, y1: 0.4, x2: 0.84, y2: 0.46, conf: 0.8, source: 'head' },
      ]),
      // t=28s: 3 distant/small oblique heads >= 6s away => MUST win Scene 2!
      makeSample(28, [
        { x1: 0.15, y1: 0.42, x2: 0.19, y2: 0.47, conf: 0.82, source: 'head' },
        { x1: 0.45, y1: 0.44, x2: 0.48, y2: 0.49, conf: 0.78, source: 'head' },
        { x1: 0.72, y1: 0.41, x2: 0.76, y2: 0.47, conf: 0.8, source: 'head' },
      ]),
      // t=36s: single large face
      makeSample(36, [{ x1: 0.35, y1: 0.25, x2: 0.58, y2: 0.55, conf: 0.88, source: 'face' }]),
    ];

    const [scene1, scene2] = selectRepresentativeTwoScenes(samples, durationSec);
    expect(scene1.timeSec).toBe(10);
    expect(scene2.timeSec).toBe(28);
    expect(Math.abs(scene2.timeSec - scene1.timeSec)).toBeGreaterThanOrEqual(
      Math.max(0.15 * durationSec, 3.0),
    );
  });

  it('handles 0-face videos, static videos, and very short clips gracefully', () => {
    // 0-face video (30s)
    const zeroFaceSamples = [0, 6, 12, 18, 24, 30].map((t) => makeSample(t, []));
    const [z1, z2] = selectRepresentativeTwoScenes(zeroFaceSamples, 30);
    expect(z1.timeSec).not.toBe(z2.timeSec);
    expect(Math.abs(z2.timeSec - z1.timeSec)).toBeGreaterThanOrEqual(4.5);

    // Very short 1.5s clip (< 3.0s minimum separation)
    const shortSamples = [0.1, 0.7, 1.4].map((t) =>
      makeSample(t, [{ x1: 0.4, y1: 0.4, x2: 0.5, y2: 0.5, conf: 0.8, source: 'head' }]),
    );
    const [s1, s2] = selectRepresentativeTwoScenes(shortSamples, 1.5);
    expect(s1.timeSec).not.toBe(s2.timeSec);
  });
});
