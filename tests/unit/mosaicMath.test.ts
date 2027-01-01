import { describe, expect, it } from 'vitest';
import {
  MOSAIC_DEFAULTS,
  coarsenessToBlocksAcrossHead,
  computeEffectiveTilePx,
} from '../../src/config/constants';
import type { Detection, MosaicMaskItem, MosaicSettings } from '../../src/types/domain';
import { computeOutputDimensions } from '../../src/video/capabilities';
import {
  MAX_SHADER_MASKS,
  buildMaskShaderData,
  computeTrackGridSeed,
  detectionToMosaicMask,
  detectionsToMosaicMasks,
  transformUprightUv,
} from '../../src/video/mosaicRenderer';

const BASE_SETTINGS: MosaicSettings = {
  scalePct: MOSAIC_DEFAULTS.DEFAULT_SCALE_PCT,
  coarseness: MOSAIC_DEFAULTS.DEFAULT_COARSENESS,
  sizingMode: 'adaptive',
  fixedTilePx: 24,
  style: 'irreversible_mosaic',
  sensitivity: 'standard',
  enableSportsTiling: false,
  keepAudio: true,
  outputResolutionCap: 'original',
  trimToMaxDuration: false,
};

describe('computeOutputDimensions', () => {
  it('forces even dimensions and preserves 4K aspect ratio for original cap', () => {
    expect(computeOutputDimensions(3840, 2160, 'original')).toEqual({ width: 3840, height: 2160 });
    expect(computeOutputDimensions(1921, 1081, 'original')).toEqual({ width: 1920, height: 1080 });
    expect(computeOutputDimensions(1279, 719, 'original')).toEqual({ width: 1278, height: 718 });
  });

  it('downscales 4K landscape cleanly to 1080p and 720p', () => {
    expect(computeOutputDimensions(3840, 2160, '1080p')).toEqual({ width: 1920, height: 1080 });
    expect(computeOutputDimensions(3840, 2160, '720p')).toEqual({ width: 1280, height: 720 });
  });

  it('preserves portrait orientation when downscaling 4K and 1080p vertical videos', () => {
    expect(computeOutputDimensions(2160, 3840, '1080p')).toEqual({ width: 1080, height: 1920 });
    expect(computeOutputDimensions(2160, 3840, '720p')).toEqual({ width: 720, height: 1280 });
    expect(computeOutputDimensions(1080, 1920, '720p')).toEqual({ width: 720, height: 1280 });
  });

  it('never upscales videos smaller than the selected resolution cap', () => {
    expect(computeOutputDimensions(1280, 720, '1080p')).toEqual({ width: 1280, height: 720 });
    expect(computeOutputDimensions(640, 360, '720p')).toEqual({ width: 640, height: 360 });
  });

  it('enforces minimum even dimension floor of 16px', () => {
    expect(computeOutputDimensions(8, 12, 'original')).toEqual({ width: 16, height: 16 });
    expect(computeOutputDimensions(0, -100, '720p')).toEqual({ width: 16, height: 16 });
  });
});

describe('computeEffectiveTilePx & coarseness math', () => {
  it('maps coarseness 1..10 monotonically from fine to coarse block counts', () => {
    expect(coarsenessToBlocksAcrossHead(1)).toBeCloseTo(MOSAIC_DEFAULTS.BLOCKS_AT_LEVEL_1, 5);
    expect(coarsenessToBlocksAcrossHead(10)).toBeCloseTo(MOSAIC_DEFAULTS.BLOCKS_AT_LEVEL_10, 5);
    expect(coarsenessToBlocksAcrossHead(7)).toBeLessThan(coarsenessToBlocksAcrossHead(4));
  });

  it('enforces absolute minimum tile floor (12px and 1.5% of frame height)', () => {
    // 1080p frame -> 1.5% of 1080 = 16.2 -> ceil = 17px floor
    const tinyHeadTile = computeEffectiveTilePx(20, 1080, 1, 'adaptive');
    expect(tinyHeadTile).toBe(17);

    // 480p frame -> 1.5% of 480 = 7.2 -> clamped by 12px floor
    const lowResFloor = computeEffectiveTilePx(10, 480, 1, 'adaptive');
    expect(lowResFloor).toBe(MOSAIC_DEFAULTS.MIN_TILE_PX_FLOOR);

    // Fixed mode also cannot bypass minimum security floor
    const fixedBelowFloor = computeEffectiveTilePx(200, 1080, 5, 'fixed', 6);
    expect(fixedBelowFloor).toBe(17);
  });

  it('scales adaptively for close-up heads while respecting MAX_TILE_PX', () => {
    const closeUp = computeEffectiveTilePx(450, 1080, 10, 'adaptive');
    // 450 / 3 = 150 -> capped at MAX_TILE_PX (128)
    expect(closeUp).toBe(MOSAIC_DEFAULTS.MAX_TILE_PX);

    const midHeadFine = computeEffectiveTilePx(240, 1080, 2, 'adaptive');
    const midHeadCoarse = computeEffectiveTilePx(240, 1080, 9, 'adaptive');
    expect(midHeadCoarse).toBeGreaterThan(midHeadFine);
  });
});

describe('transformUprightUv & mask coordinate transforms', () => {
  it('maps upright UV corners accurately for 0, 90, 180, and 270 degree rotations', () => {
    expect(transformUprightUv(0.2, 0.3, 0)).toEqual({ su: 0.2, sv: 0.3 });

    // Clockwise 90°: upright top-right (1, 0) samples coded top-left (0, 0)
    const r90TopRight = transformUprightUv(1, 0, 90);
    expect(r90TopRight.su).toBeCloseTo(0, 6);
    expect(r90TopRight.sv).toBeCloseTo(0, 6);
    const r90TopLeft = transformUprightUv(0, 0, 90);
    expect(r90TopLeft.su).toBeCloseTo(0, 6);
    expect(r90TopLeft.sv).toBeCloseTo(1, 6);

    // 180°: upright top-left (0, 0) samples coded bottom-right (1, 1)
    const r180 = transformUprightUv(0, 0, 180);
    expect(r180.su).toBeCloseTo(1, 6);
    expect(r180.sv).toBeCloseTo(1, 6);

    // 270°: upright top-left (0, 0) samples coded top-right (1, 0)
    const r270TopLeft = transformUprightUv(0, 0, 270);
    expect(r270TopLeft.su).toBeCloseTo(1, 6);
    expect(r270TopLeft.sv).toBeCloseTo(0, 6);
    const r270BottomLeft = transformUprightUv(0, 1, 270);
    expect(r270BottomLeft.su).toBeCloseTo(0, 6);
    expect(r270BottomLeft.sv).toBeCloseTo(0, 6);
  });

  it('mirrors horizontal UV before rotation when flip=true across all 4 rotations', () => {
    // 0° + flip: (u, v) -> (1 - u, v)
    const f0 = transformUprightUv(0.2, 0.3, 0, true);
    expect(f0.su).toBeCloseTo(0.8, 6);
    expect(f0.sv).toBeCloseTo(0.3, 6);

    // 90° + flip: u' = 1 - u -> (v, 1 - u') = (v, u)
    // Source top-left (0,0) rotated 90° CW -> (1,0), flipped -> (0,0)
    const f90Origin = transformUprightUv(0, 0, 90, true);
    expect(f90Origin.su).toBeCloseTo(0, 6);
    expect(f90Origin.sv).toBeCloseTo(0, 6);
    const f90Arbitrary = transformUprightUv(0.2, 0.3, 90, true);
    expect(f90Arbitrary.su).toBeCloseTo(0.3, 6);
    expect(f90Arbitrary.sv).toBeCloseTo(0.2, 6);

    // 180° + flip: u' = 1 - u -> (1 - u', 1 - v) = (u, 1 - v)
    const f180 = transformUprightUv(0.2, 0.3, 180, true);
    expect(f180.su).toBeCloseTo(0.2, 6);
    expect(f180.sv).toBeCloseTo(0.7, 6);

    // 270° + flip: u' = 1 - u -> (1 - v, u') = (1 - v, 1 - u)
    const f270 = transformUprightUv(0.2, 0.3, 270, true);
    expect(f270.su).toBeCloseTo(0.7, 6);
    expect(f270.sv).toBeCloseTo(0.8, 6);
  });

  it('applies 1.06x outward margin 1:1 for manual add overrides regardless of scalePct', () => {
    const manualBox = { x1: 0.2, y1: 0.3, x2: 0.4, y2: 0.6 };
    const bw = manualBox.x2 - manualBox.x1;
    const bh = manualBox.y2 - manualBox.y1;

    const masksLowScale = detectionsToMosaicMasks(
      [],
      { ...BASE_SETTINGS, scalePct: 90 },
      [{ id: 'm-1', action: 'add', startSec: 0, endSec: 10, box: manualBox }],
      5,
    );
    const masksHighScale = detectionsToMosaicMasks(
      [],
      { ...BASE_SETTINGS, scalePct: 190 },
      [{ id: 'm-1', action: 'add', startSec: 0, endSec: 10, box: manualBox }],
      5,
    );

    expect(masksLowScale).toHaveLength(1);
    expect(masksHighScale).toHaveLength(1);
    const m1 = masksLowScale[0]!;
    const m2 = masksHighScale[0]!;

    expect(m1.cx).toBeCloseTo(0.3, 6);
    expect(m1.cy).toBeCloseTo(0.45, 6);
    expect(m1.rx).toBeCloseTo(0.5 * bw * 1.06, 6);
    expect(m1.ry).toBeCloseTo(0.5 * bh * 1.06, 6);
    expect(m1.baseHeadW).toBeCloseTo(bw, 6);
    expect(m2.rx).toBeCloseTo(m1.rx, 6);
    expect(m2.ry).toBeCloseTo(m1.ry, 6);
  });

  it('applies anatomical base padding and scalePct accurately in detectionToMosaicMask', () => {
    const det: Detection = {
      x1: 0.4,
      y1: 0.2,
      x2: 0.6,
      y2: 0.4,
      conf: 0.92,
      source: 'head',
    };
    const mask100 = detectionToMosaicMask(det, { ...BASE_SETTINGS, scalePct: 100 }, 42);
    const mask150 = detectionToMosaicMask(det, { ...BASE_SETTINGS, scalePct: 150 }, 42);

    expect(mask100.baseHeadW).toBeCloseTo(0.2, 6);
    // Horizontal center stays symmetric at 0.5
    expect(mask100.cx).toBeCloseTo(0.5, 6);
    // Top padding (0.25) > bottom padding (0.20), so vertical center shifts slightly upward
    expect(mask100.cy).toBeLessThan(0.3);
    expect(mask150.rx).toBeCloseTo(mask100.rx * 1.5, 6);
    expect(mask150.ry).toBeCloseTo(mask100.ry * 1.5, 6);
    expect(mask100.trackId).toBe(42);
  });

  it('handles manual add and exclude overrides cleanly in detectionsToMosaicMasks', () => {
    const detections: Detection[] = [
      { x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.2, conf: 0.9, source: 'head' },
      { x1: 0.5, y1: 0.5, x2: 0.6, y2: 0.6, conf: 0.85, source: 'face' },
    ];
    const masks = detectionsToMosaicMasks(
      detections,
      BASE_SETTINGS,
      [
        {
          id: 'ex-1',
          action: 'exclude',
          startSec: 0,
          endSec: 10,
          box: { x1: 0.08, y1: 0.08, x2: 0.22, y2: 0.22 },
        },
        {
          id: 'add-1',
          action: 'add',
          startSec: 2,
          endSec: 8,
          box: { x1: 0.7, y1: 0.2, x2: 0.8, y2: 0.35 },
        },
      ],
      5,
    );

    expect(masks).toHaveLength(2);
    expect(masks.some((m) => m.source === 'manual')).toBe(true);
    expect(masks.some((m) => Math.abs(m.cx - 0.15) < 0.02)).toBe(false);
  });

  it('packs MaskShaderData deterministically and enforces MAX_SHADER_MASKS cap', () => {
    const seedA = computeTrackGridSeed(17);
    const seedB = computeTrackGridSeed(17);
    expect(seedA).toBe(seedB);
    expect(seedA).toBeGreaterThanOrEqual(0);
    expect(seedA).toBeLessThan(1);

    const manyMasks: MosaicMaskItem[] = Array.from({ length: MAX_SHADER_MASKS + 10 }, (_, idx) => ({
      cx: 0.5,
      cy: 0.5,
      rx: 0.05 + idx * 0.001,
      ry: 0.06 + idx * 0.001,
      baseHeadW: 0.1,
      trackId: idx + 1,
      source: 'detected',
      conf: 0.9,
    }));

    const data = buildMaskShaderData(manyMasks, 1920, 1080, {
      ...BASE_SETTINGS,
      style: 'solid_mask',
    });

    expect(data.count).toBe(MAX_SHADER_MASKS);
    expect(data.effectiveTilePxList).toHaveLength(MAX_SHADER_MASKS);
    // Largest mask should be prioritized first when overflowing MAX_SHADER_MASKS
    expect(data.centerRadius[2]).toBeCloseTo(0.05 + (MAX_SHADER_MASKS + 9) * 0.001, 5);
    // styleFlag = 1.0 for solid_mask
    expect(data.params[3]).toBe(1.0);
    // outward feather ratio matches constant
    expect(data.params[2]).toBeCloseTo(MOSAIC_DEFAULTS.OUTWARD_FEATHER_RATIO, 6);
  });
});
