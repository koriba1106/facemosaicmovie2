import * as ort from 'onnxruntime-web';
import {
  HEAD_DIRECTION_CLASSES,
  TRACKING_CONFIG,
  WHOLEBODY34_CLASSES,
} from '../config/constants.ts';
import { ASSET_INTEGRITY } from '../generated/asset-integrity.ts';
import { fetchVerifiedAsset } from '../security/assetIntegrity.ts';
import type {
  Detection,
  DetectionSource,
  ExecutionProviderTier,
  NormalizedBox,
  SensitivityMode,
} from '../types/domain.ts';
import { AppError } from '../types/errors.ts';
import { computeColorHistogram16 } from './cmcOpticalFlow.ts';

export interface FrameInput {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

export interface DetectOptions {
  sensitivity?: SensitivityMode;
  enableSportsTiling?: boolean;
  /** Optional hint from previous frame's smallest detected head width ratio */
  prevMinHeadWidthRatio?: number;
  /** Explicit override for minimum confidence threshold */
  scoreThreshold?: number;
  /** Whether to attach 16-bin HSV color histogram to each detection (default true) */
  computeColorHistograms?: boolean;
}

export interface HeadDetectorBackend {
  init(): Promise<void>;
  detect(frame: FrameInput, options?: DetectOptions): Promise<Detection[]>;
  getTier(): ExecutionProviderTier;
  dispose(): Promise<void>;
}

export type Deimv2RowLayout = 'xyxy_score_cls' | 'cls_xyxy_score' | 'auto';
export type Deimv2CoordSpace = 'auto' | 'normalized' | 'input_pixels';

export interface Deimv2ModelSpec {
  /** Key inside ASSET_INTEGRITY manifest (default 'models/deimv2_wholebody34_n.onnx') */
  modelAssetKey: string;
  /** Fallback direct URL if not in ASSET_INTEGRITY */
  modelUrl: string;
  /** Self-hosted ORT WASM asset directory (default './assets/ort/') */
  wasmPaths: string;
  /** Input tensor name override (auto-detected from session.inputNames if omitted) */
  inputName?: string;
  /** Output tensor name override (auto-detected if omitted) */
  outputName?: string;
  /** Expected model input width (auto-adapted from session metadata when static) */
  inputWidth: number;
  /** Expected model input height (auto-adapted from session metadata when static) */
  inputHeight: number;
  /** Pixel normalization range: '0_1' for HGNetv2/DEIMv2-n, '0_255' for raw-pixel models */
  inputRange: '0_1' | '0_255';
  /** Channel order: 'rgb' (default) or 'bgr' */
  channelOrder: 'rgb' | 'bgr';
  /** Row layout for [1, N, 6] output tensors (verified default: 'xyxy_score_cls') */
  rowLayout: Deimv2RowLayout;
  /** Coordinate space of raw model output boxes (verified default: 'input_pixels') */
  coordSpace: Deimv2CoordSpace;
  /** Optional pre-loaded model bytes (skips fetch) */
  modelBytes?: ArrayBuffer | Uint8Array;
  /** Optional external verified asset fetcher callback */
  fetchVerifiedAsset?: (assetKeyOrUrl: string) => Promise<ArrayBuffer>;
}

export const DEFAULT_DEIMV2_MODEL_SPEC: Readonly<Deimv2ModelSpec> = {
  modelAssetKey: 'models/deimv2_wholebody34_n.onnx',
  modelUrl: './assets/models/deimv2_wholebody34_n.onnx',
  wasmPaths: './assets/ort/',
  inputName: 'images',
  outputName: 'output0',
  inputWidth: 640,
  inputHeight: 640,
  inputRange: '0_1',
  channelOrder: 'rgb',
  rowLayout: 'xyxy_score_cls',
  coordSpace: 'input_pixels',
};

export interface RawTensorView {
  readonly data: ArrayLike<number | bigint>;
  readonly dims: readonly number[];
}

export interface ParseDeimv2Options {
  inputWidth?: number;
  inputHeight?: number;
  minScore?: number;
  minBodyScore?: number;
  rowLayout?: Deimv2RowLayout;
  coordSpace?: Deimv2CoordSpace;
  headMergeIoU?: number;
  includeBodyPriors?: boolean;
}

interface NavigatorWithGpu {
  gpu?: {
    requestAdapter?: () => Promise<unknown | null>;
  };
  hardwareConcurrency?: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Computes Axis-Aligned Intersection-over-Union between two normalized boxes. */
export function computeBoxIoU(a: NormalizedBox, b: NormalizedBox): number {
  const ix1 = a.x1 > b.x1 ? a.x1 : b.x1;
  const iy1 = a.y1 > b.y1 ? a.y1 : b.y1;
  const ix2 = a.x2 < b.x2 ? a.x2 : b.x2;
  const iy2 = a.y2 < b.y2 ? a.y2 : b.y2;
  const iw = ix2 - ix1;
  const ih = iy2 - iy1;
  if (iw <= 0 || ih <= 0) return 0;

  const inter = iw * ih;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 1e-12 ? inter / union : 0;
}

function computeIntersectionOverFirst(a: NormalizedBox, b: NormalizedBox): number {
  const ix1 = a.x1 > b.x1 ? a.x1 : b.x1;
  const iy1 = a.y1 > b.y1 ? a.y1 : b.y1;
  const ix2 = a.x2 < b.x2 ? a.x2 : b.x2;
  const iy2 = a.y2 < b.y2 ? a.y2 : b.y2;
  const iw = ix2 - ix1;
  const ih = iy2 - iy1;
  if (iw <= 0 || ih <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  return areaA > 1e-12 ? (iw * ih) / areaA : 0;
}

interface RawRow {
  classId: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

function readNum(arr: ArrayLike<number | bigint>, idx: number): number {
  const v = arr[idx];
  if (v === undefined) return 0;
  return typeof v === 'bigint' ? Number(v) : v;
}

function detectSixColumnLayout(data: ArrayLike<number | bigint>, numRows: number): 'xyxy_score_cls' | 'cls_xyxy_score' {
  let votesXyxyFirst = 0;
  let votesClsFirst = 0;
  const limit = Math.min(numRows, 100);

  for (let i = 0; i < limit; i++) {
    const off = i * 6;
    const c0 = readNum(data, off);
    const c1 = readNum(data, off + 1);
    const c2 = readNum(data, off + 2);
    const c3 = readNum(data, off + 3);
    const c4 = readNum(data, off + 4);
    const c5 = readNum(data, off + 5);

    const c5IsClass = Number.isInteger(c5) && c5 >= 0 && c5 <= 33;
    const c4IsScore = c4 > 0.01 && c4 <= 1.0001;
    const xyxyValid = c2 > c0 && c3 > c1;

    const c0IsClass = Number.isInteger(c0) && c0 >= 0 && c0 <= 33;
    const c5IsScore = c5 > 0.01 && c5 <= 1.0001;
    const clsXyxyValid = c3 > c1 && c4 > c2;

    if (c5IsClass && c4IsScore && xyxyValid) votesXyxyFirst++;
    if (c0IsClass && c5IsScore && clsXyxyValid) votesClsFirst++;
  }

  return votesClsFirst > votesXyxyFirst ? 'cls_xyxy_score' : 'xyxy_score_cls';
}

function extractRawRows(
  outputs: Readonly<Record<string, RawTensorView>>,
  rowLayout: Deimv2RowLayout,
): RawRow[] {
  const entries = Object.entries(outputs);
  if (entries.length === 0) return [];

  // Format A: Single combined tensor [1, N, 6] or [N, 6] (or [1, N, 7])
  for (const [, tensor] of entries) {
    const dims = tensor.dims;
    const lastDim = dims[dims.length - 1] ?? 0;
    if ((dims.length === 3 || dims.length === 2) && (lastDim === 6 || lastDim === 7)) {
      const numRows = dims.length === 3 ? (dims[1] ?? 0) : (dims[0] ?? 0);
      if (numRows <= 0) return [];

      const rows: RawRow[] = [];
      if (lastDim === 6) {
        const resolvedLayout =
          rowLayout === 'auto' ? detectSixColumnLayout(tensor.data, numRows) : rowLayout;

        for (let i = 0; i < numRows; i++) {
          const off = i * 6;
          if (resolvedLayout === 'xyxy_score_cls') {
            const x1 = readNum(tensor.data, off);
            const y1 = readNum(tensor.data, off + 1);
            const x2 = readNum(tensor.data, off + 2);
            const y2 = readNum(tensor.data, off + 3);
            const score = readNum(tensor.data, off + 4);
            const classId = Math.round(readNum(tensor.data, off + 5));
            rows.push({ classId, x1, y1, x2, y2, score });
          } else {
            const classId = Math.round(readNum(tensor.data, off));
            const x1 = readNum(tensor.data, off + 1);
            const y1 = readNum(tensor.data, off + 2);
            const x2 = readNum(tensor.data, off + 3);
            const y2 = readNum(tensor.data, off + 4);
            const score = readNum(tensor.data, off + 5);
            rows.push({ classId, x1, y1, x2, y2, score });
          }
        }
      } else {
        // [batch_id, class_id, score, x1, y1, x2, y2]
        for (let i = 0; i < numRows; i++) {
          const off = i * 7;
          const classId = Math.round(readNum(tensor.data, off + 1));
          const score = readNum(tensor.data, off + 2);
          const x1 = readNum(tensor.data, off + 3);
          const y1 = readNum(tensor.data, off + 4);
          const x2 = readNum(tensor.data, off + 5);
          const y2 = readNum(tensor.data, off + 6);
          rows.push({ classId, x1, y1, x2, y2, score });
        }
      }
      return rows;
    }
  }

  // Format B: Multi-output [labels, boxes, scores]
  let boxesTensor: RawTensorView | null = null;
  let labelsTensor: RawTensorView | null = null;
  let scoresTensor: RawTensorView | null = null;

  const remaining1D2D: Array<[string, RawTensorView]> = [];
  for (const [name, tensor] of entries) {
    const lastDim = tensor.dims[tensor.dims.length - 1] ?? 0;
    const lower = name.toLowerCase();
    if (lastDim === 4 && (tensor.dims.length === 2 || tensor.dims.length === 3)) {
      boxesTensor = tensor;
    } else if (lower.includes('label') || lower.includes('class')) {
      labelsTensor = tensor;
    } else if (lower.includes('score') || lower.includes('conf')) {
      scoresTensor = tensor;
    } else {
      remaining1D2D.push([name, tensor]);
    }
  }

  if (boxesTensor) {
    // Disambiguate unlabeled remaining tensors by value types/range
    for (const [, tensor] of remaining1D2D) {
      if (!labelsTensor && isLikelyIntegerLabels(tensor)) {
        labelsTensor = tensor;
      } else if (!scoresTensor) {
        scoresTensor = tensor;
      } else if (!labelsTensor) {
        labelsTensor = tensor;
      }
    }

    if (labelsTensor && scoresTensor) {
      const dims = boxesTensor.dims;
      const numRows = dims.length === 3 ? (dims[1] ?? 0) : (dims[0] ?? 0);
      const rows: RawRow[] = [];
      for (let i = 0; i < numRows; i++) {
        const bOff = i * 4;
        rows.push({
          classId: Math.round(readNum(labelsTensor.data, i)),
          x1: readNum(boxesTensor.data, bOff),
          y1: readNum(boxesTensor.data, bOff + 1),
          x2: readNum(boxesTensor.data, bOff + 2),
          y2: readNum(boxesTensor.data, bOff + 3),
          score: readNum(scoresTensor.data, i),
        });
      }
      return rows;
    }
  }

  return [];
}

function isLikelyIntegerLabels(tensor: RawTensorView): boolean {
  const len = Math.min(tensor.data.length, 64);
  if (len === 0) return false;
  const first = tensor.data[0];
  if (typeof first === 'bigint') return true;
  if (tensor.data instanceof Int32Array || tensor.data instanceof Uint8Array || tensor.data instanceof Int16Array) {
    return true;
  }
  let hasIntegerAboveOne = false;
  for (let i = 0; i < len; i++) {
    const v = readNum(tensor.data, i);
    if (!Number.isInteger(v)) return false;
    if (v > 1) hasIntegerAboveOne = true;
  }
  return hasIntegerAboveOne;
}

/**
 * 1-pass `body_prior` occlusion/blur rescue:
 * For every detected body box without an associated head detection in its upper 28% region,
 * synthesizes a `body_prior` head candidate in `[27.5%..72.5%]` width x `[0..26%]` height.
 */
export function synthesizeBodyPriors(
  heads: readonly Detection[],
  bodies: readonly NormalizedBox[],
  bodyScores?: readonly number[],
  minBodyScore: number = TRACKING_CONFIG.LOW_CONF_THRESHOLD,
): Detection[] {
  const priors: Detection[] = [];

  for (let i = 0; i < bodies.length; i++) {
    const body = bodies[i];
    if (!body) continue;
    const bodyScore = bodyScores ? (bodyScores[i] ?? 1) : 1;
    if (bodyScore < minBodyScore) continue;

    const bw = body.x2 - body.x1;
    const bh = body.y2 - body.y1;
    if (bw <= 1e-4 || bh <= 1e-4) continue;

    // Upper 28% region of the detected body
    const upperRegion: NormalizedBox = {
      x1: body.x1,
      y1: body.y1,
      x2: body.x2,
      y2: body.y1 + 0.28 * bh,
    };

    // Slightly relaxed association band for tilted or leaning heads
    const assocX1 = body.x1 - 0.1 * bw;
    const assocX2 = body.x2 + 0.1 * bw;
    const assocY1 = body.y1 - 0.08 * bh;
    const assocY2 = upperRegion.y2 + 0.04 * bh;

    let hasAssociatedHead = false;
    for (let j = 0; j < heads.length; j++) {
      const head = heads[j];
      if (!head) continue;
      const hcx = 0.5 * (head.x1 + head.x2);
      const hcy = 0.5 * (head.y1 + head.y2);

      const centerInUpper = hcx >= assocX1 && hcx <= assocX2 && hcy >= assocY1 && hcy <= assocY2;
      if (
        centerInUpper ||
        computeBoxIoU(head, upperRegion) >= 0.12 ||
        computeIntersectionOverFirst(head, upperRegion) >= 0.35
      ) {
        hasAssociatedHead = true;
        break;
      }
    }

    if (!hasAssociatedHead) {
      const x1 = clamp01(body.x1 + 0.275 * bw);
      const x2 = clamp01(body.x1 + 0.725 * bw);
      const y1 = clamp01(body.y1);
      const y2 = clamp01(body.y1 + 0.26 * bh);
      if (x2 > x1 + 1e-4 && y2 > y1 + 1e-4) {
        priors.push({
          x1,
          y1,
          x2,
          y2,
          conf: TRACKING_CONFIG.BODY_PRIOR_CONF,
          source: 'body_prior',
        });
      }
    }
  }

  return priors;
}

const SOURCE_PRIORITY: Record<DetectionSource, number> = {
  manual: 4,
  head: 3,
  face: 2,
  body_prior: 1,
};

interface WbfCluster {
  weightedBox: NormalizedBox;
  weightSum: number;
  maxConf: number;
  source: DetectionSource;
  colorHist?: Float32Array;
}

/**
 * Weighted Boxes Fusion (WBF) for fusing multi-class head detections or
 * overlapping 2x2 tile detections cleanly without losing localization accuracy.
 */
export function weightedBoxesFusion(
  detections: readonly Detection[],
  iouThreshold: number = TRACKING_CONFIG.NMS_IOU_THRESHOLD,
  skipBoxThreshold = 0.0,
): Detection[] {
  const filtered: Detection[] = [];
  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    if (!d) continue;
    if (d.conf >= skipBoxThreshold && d.x2 > d.x1 && d.y2 > d.y1) {
      filtered.push(d);
    }
  }
  if (filtered.length <= 1) {
    return filtered.map((d) => ({ ...d }));
  }

  // Sort high-priority sources and higher confidence first
  filtered.sort((a, b) => {
    const aIsPrior = a.source === 'body_prior' ? 1 : 0;
    const bIsPrior = b.source === 'body_prior' ? 1 : 0;
    if (aIsPrior !== bIsPrior) return aIsPrior - bIsPrior;
    return b.conf - a.conf;
  });

  const clusters: WbfCluster[] = [];

  for (let i = 0; i < filtered.length; i++) {
    const det = filtered[i];
    if (!det) continue;

    let bestClusterIdx = -1;
    let bestIoU = iouThreshold;

    for (let c = 0; c < clusters.length; c++) {
      const cluster = clusters[c];
      if (!cluster) continue;

      const iou = computeBoxIoU(det, cluster.weightedBox);
      // If a real head/face already covers a body_prior, suppress the body_prior
      const effectiveThresh =
        det.source === 'body_prior' && cluster.source !== 'body_prior'
          ? Math.min(iouThreshold, 0.3)
          : iouThreshold;

      if (iou >= effectiveThresh && iou >= bestIoU) {
        bestIoU = iou;
        bestClusterIdx = c;
      }
    }

    if (bestClusterIdx === -1) {
      clusters.push({
        weightedBox: { x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2 },
        weightSum: Math.max(det.conf, 1e-4),
        maxConf: det.conf,
        source: det.source,
        colorHist: det.colorHist,
      });
    } else {
      const cluster = clusters[bestClusterIdx];
      if (!cluster) continue;

      // Do not allow a lower-trust body_prior to drag a real head box's coordinates
      if (det.source === 'body_prior' && cluster.source !== 'body_prior') {
        continue;
      }

      const w = Math.max(det.conf, 1e-4);
      const newSum = cluster.weightSum + w;
      cluster.weightedBox = {
        x1: (cluster.weightedBox.x1 * cluster.weightSum + det.x1 * w) / newSum,
        y1: (cluster.weightedBox.y1 * cluster.weightSum + det.y1 * w) / newSum,
        x2: (cluster.weightedBox.x2 * cluster.weightSum + det.x2 * w) / newSum,
        y2: (cluster.weightedBox.y2 * cluster.weightSum + det.y2 * w) / newSum,
      };
      cluster.weightSum = newSum;
      if (det.conf > cluster.maxConf) {
        cluster.maxConf = det.conf;
      }
      if (SOURCE_PRIORITY[det.source] > SOURCE_PRIORITY[cluster.source]) {
        cluster.source = det.source;
      }
      if (!cluster.colorHist && det.colorHist) {
        cluster.colorHist = det.colorHist;
      }
    }
  }

  const fused: Detection[] = clusters.map((c) => {
    const out: Detection = {
      x1: clamp01(c.weightedBox.x1),
      y1: clamp01(c.weightedBox.y1),
      x2: clamp01(c.weightedBox.x2),
      y2: clamp01(c.weightedBox.y2),
      conf: c.maxConf,
      source: c.source,
    };
    if (c.colorHist) {
      out.colorHist = c.colorHist;
    }
    return out;
  });

  fused.sort((a, b) => b.conf - a.conf);
  return fused;
}

/**
 * Pure post-processing parser for DEIMv2-Wholebody34 outputs:
 * - Auto-detects `[1, N, 6]` (`[x1, y1, x2, y2, score, classId]` default or `[classId, x1, y1, x2, y2, score]`)
 *   and multi-output `[labels, boxes, scores]`.
 * - Fuses Class 7 (`HEAD`) + Class 8..15 (`FRONT`..`LEFT_FRONT` including `BACK`) for 360-deg recall.
 * - Promotes uncovered Class 16 (`FACE`) boxes with anatomical head expansion.
 * - Runs 1-pass `body_prior` occlusion/blur rescue on uncovered Class 0 (`BODY`) boxes.
 */
export function parseDeimv2Output(
  outputs: Readonly<Record<string, RawTensorView>>,
  options: ParseDeimv2Options = {},
): Detection[] {
  const inputWidth = options.inputWidth ?? DEFAULT_DEIMV2_MODEL_SPEC.inputWidth;
  const inputHeight = options.inputHeight ?? DEFAULT_DEIMV2_MODEL_SPEC.inputHeight;
  const minScore = options.minScore ?? TRACKING_CONFIG.LOW_CONF_THRESHOLD;
  const minBodyScore = options.minBodyScore ?? minScore;
  const rowLayout = options.rowLayout ?? 'xyxy_score_cls';
  const coordSpace = options.coordSpace ?? 'auto';
  const headMergeIoU = options.headMergeIoU ?? 0.45;
  const includeBodyPriors = options.includeBodyPriors ?? true;

  const rawRows = extractRawRows(outputs, rowLayout);
  if (rawRows.length === 0) return [];

  // Determine whether coordinates are in model pixel space or already normalized [0..1]
  let usePixelScale = coordSpace === 'input_pixels';
  if (coordSpace === 'auto') {
    for (let i = 0; i < rawRows.length; i++) {
      const r = rawRows[i];
      if (!r || r.score < 0.01) continue;
      if (Math.abs(r.x1) > 1.5 || Math.abs(r.y1) > 1.5 || Math.abs(r.x2) > 1.5 || Math.abs(r.y2) > 1.5) {
        usePixelScale = true;
        break;
      }
    }
  }

  const invW = usePixelScale ? 1 / Math.max(1, inputWidth) : 1;
  const invH = usePixelScale ? 1 / Math.max(1, inputHeight) : 1;

  const rawHeadAndDir: Detection[] = [];
  const rawFaces: Detection[] = [];
  const bodies: NormalizedBox[] = [];
  const bodyScores: number[] = [];

  for (let i = 0; i < rawRows.length; i++) {
    const r = rawRows[i];
    if (!r || !Number.isFinite(r.score) || r.score < minScore) continue;

    const nx1 = clamp01(Math.min(r.x1, r.x2) * invW);
    const ny1 = clamp01(Math.min(r.y1, r.y2) * invH);
    const nx2 = clamp01(Math.max(r.x1, r.x2) * invW);
    const ny2 = clamp01(Math.max(r.y1, r.y2) * invH);
    if (nx2 - nx1 <= 1e-4 || ny2 - ny1 <= 1e-4) continue;

    const conf = clamp01(r.score);
    const cls = r.classId;
    const boxW = nx2 - nx1;
    const boxH = ny2 - ny1;

    if (cls === WHOLEBODY34_CLASSES.HEAD || HEAD_DIRECTION_CLASSES.has(cls)) {
      const aspect = boxW / Math.max(boxH, 1e-4);
      if (
        aspect < TRACKING_CONFIG.MIN_HEAD_ASPECT_RATIO ||
        aspect > TRACKING_CONFIG.MAX_HEAD_ASPECT_RATIO
      ) {
        continue;
      }
      rawHeadAndDir.push({ x1: nx1, y1: ny1, x2: nx2, y2: ny2, conf, source: 'head' });
    } else if (cls === WHOLEBODY34_CLASSES.FACE) {
      const aspect = boxW / Math.max(boxH, 1e-4);
      if (
        aspect < TRACKING_CONFIG.MIN_HEAD_ASPECT_RATIO ||
        aspect > TRACKING_CONFIG.MAX_HEAD_ASPECT_RATIO
      ) {
        continue;
      }
      rawFaces.push({ x1: nx1, y1: ny1, x2: nx2, y2: ny2, conf, source: 'face' });
    } else if (cls === WHOLEBODY34_CLASSES.BODY) {
      bodies.push({ x1: nx1, y1: ny1, x2: nx2, y2: ny2 });
      bodyScores.push(conf);
    }
  }

  // 1. Merge Class 7 (HEAD) + Class 8..15 (360-deg head directions including BACK) via WBF
  const mergedHeads = weightedBoxesFusion(rawHeadAndDir, headMergeIoU, minScore);

  // 2. Fuse Class 16 (FACE) if not already covered by a HEAD box (expanding slightly to full head)
  const fusedFaces = weightedBoxesFusion(rawFaces, headMergeIoU, minScore);
  for (let i = 0; i < fusedFaces.length; i++) {
    const face = fusedFaces[i];
    if (!face) continue;

    let covered = false;
    for (let j = 0; j < mergedHeads.length; j++) {
      const head = mergedHeads[j];
      if (!head) continue;
      if (computeBoxIoU(face, head) >= 0.25 || computeIntersectionOverFirst(face, head) >= 0.55) {
        covered = true;
        break;
      }
    }

    if (!covered) {
      const fw = face.x2 - face.x1;
      const fh = face.y2 - face.y1;
      // Expand face box slightly toward full anatomical head (forehead/hair + ears + chin)
      mergedHeads.push({
        x1: clamp01(face.x1 - 0.15 * fw),
        y1: clamp01(face.y1 - 0.3 * fh),
        x2: clamp01(face.x2 + 0.15 * fw),
        y2: clamp01(face.y2 + 0.1 * fh),
        conf: face.conf,
        source: 'face',
      });
    }
  }

  // 3. 1-pass body_prior occlusion/blur rescue
  if (includeBodyPriors && bodies.length > 0) {
    const priors = synthesizeBodyPriors(mergedHeads, bodies, bodyScores, minBodyScore);
    for (let i = 0; i < priors.length; i++) {
      const p = priors[i];
      if (p) mergedHeads.push(p);
    }
  }

  mergedHeads.sort((a, b) => b.conf - a.conf);
  return mergedHeads;
}

/**
 * Guards 2x2 tile detections against giant cropped foreground artifacts and
 * partial detections clipped against an inner tile border.
 */
export function isTileCandidateValid(
  tile: NormalizedBox,
  nx1: number,
  ny1: number,
  nx2: number,
  ny2: number,
): boolean {
  const bw = nx2 - nx1;
  const bh = ny2 - ny1;
  if (
    bw <= 1e-4 ||
    bh <= 1e-4 ||
    bw > TRACKING_CONFIG.TILE_MAX_BOX_RATIO ||
    bh > TRACKING_CONFIG.TILE_MAX_BOX_RATIO
  ) {
    return false;
  }

  const margin = TRACKING_CONFIG.TILE_INNER_BORDER_MARGIN;
  if (tile.x1 > 1e-6 && nx1 < margin) return false;
  if (tile.x2 < 1 - 1e-6 && nx2 > 1 - margin) return false;
  if (tile.y1 > 1e-6 && ny1 < margin) return false;
  if (tile.y2 < 1 - 1e-6 && ny2 > 1 - margin) return false;

  return true;
}

/**
 * Generates 4 overlapping 2x2 ROI tiles in normalized [0..1] coordinates.
 * Default 15% overlap => each tile spans 0.575 x 0.575, overlapping [0.425..0.575].
 */
export function generateOverlapTiles2x2(overlap = 0.15): NormalizedBox[] {
  const clampedOverlap = Math.max(0, Math.min(0.4, overlap));
  const span = 0.5 + clampedOverlap * 0.5;
  const start2 = 1.0 - span;
  return [
    { x1: 0, y1: 0, x2: span, y2: span },
    { x1: start2, y1: 0, x2: 1, y2: span },
    { x1: 0, y1: start2, x2: span, y2: 1 },
    { x1: start2, y1: start2, x2: 1, y2: 1 },
  ];
}

/** Maps a detection box in tile-local [0..1] coordinates back to global [0..1] frame space. */
export function mapTileBoxToGlobal(det: Detection, tile: NormalizedBox): Detection {
  const tw = tile.x2 - tile.x1;
  const th = tile.y2 - tile.y1;
  const mapped: Detection = {
    x1: clamp01(tile.x1 + det.x1 * tw),
    y1: clamp01(tile.y1 + det.y1 * th),
    x2: clamp01(tile.x1 + det.x2 * tw),
    y2: clamp01(tile.y1 + det.y2 * th),
    conf: det.conf,
    source: det.source,
  };
  if (det.colorHist) {
    mapped.colorHist = det.colorHist;
  }
  return mapped;
}

/**
 * Resizes a normalized ROI crop of an RGBA buffer directly into a CHW float32 tensor
 * buffer (`[1, 3, dstH, dstW]`) without letterboxing (exact DEIMv2 preprocessing).
 */
function preprocessRgbaCropToChw(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  crop: NormalizedBox,
  dstW: number,
  dstH: number,
  inputRange: '0_1' | '0_255',
  channelOrder: 'rgb' | 'bgr',
  outBuffer: Float32Array,
): void {
  const cropX0 = crop.x1 * srcW;
  const cropY0 = crop.y1 * srcH;
  const cropW = Math.max(1, (crop.x2 - crop.x1) * srcW);
  const cropH = Math.max(1, (crop.y2 - crop.y1) * srcH);

  const scale = inputRange === '0_1' ? 1 / 255 : 1;
  const planeSize = dstW * dstH;
  const rPlane = channelOrder === 'rgb' ? 0 : 2 * planeSize;
  const gPlane = planeSize;
  const bPlane = channelOrder === 'rgb' ? 2 * planeSize : 0;

  for (let dy = 0; dy < dstH; dy++) {
    const sy = cropY0 + ((dy + 0.5) * cropH) / dstH - 0.5;
    const clampedY = sy < 0 ? 0 : sy > srcH - 1 ? srcH - 1 : sy;
    const y0 = Math.floor(clampedY);
    const y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    const fy = clampedY - y0;
    const wy0 = 1 - fy;

    const row0 = y0 * srcW * 4;
    const row1 = y1 * srcW * 4;
    const dstRow = dy * dstW;

    for (let dx = 0; dx < dstW; dx++) {
      const sx = cropX0 + ((dx + 0.5) * cropW) / dstW - 0.5;
      const clampedX = sx < 0 ? 0 : sx > srcW - 1 ? srcW - 1 : sx;
      const x0 = Math.floor(clampedX);
      const x1 = x0 + 1 < srcW ? x0 + 1 : x0;
      const fx = clampedX - x0;
      const wx0 = 1 - fx;

      const w00 = wx0 * wy0;
      const w10 = fx * wy0;
      const w01 = wx0 * fy;
      const w11 = fx * fy;

      const i00 = row0 + x0 * 4;
      const i10 = row0 + x1 * 4;
      const i01 = row1 + x0 * 4;
      const i11 = row1 + x1 * 4;

      const r =
        (rgba[i00] ?? 0) * w00 +
        (rgba[i10] ?? 0) * w10 +
        (rgba[i01] ?? 0) * w01 +
        (rgba[i11] ?? 0) * w11;
      const g =
        (rgba[i00 + 1] ?? 0) * w00 +
        (rgba[i10 + 1] ?? 0) * w10 +
        (rgba[i01 + 1] ?? 0) * w01 +
        (rgba[i11 + 1] ?? 0) * w11;
      const b =
        (rgba[i00 + 2] ?? 0) * w00 +
        (rgba[i10 + 2] ?? 0) * w10 +
        (rgba[i01 + 2] ?? 0) * w01 +
        (rgba[i11 + 2] ?? 0) * w11;

      const dstIdx = dstRow + dx;
      outBuffer[rPlane + dstIdx] = r * scale;
      outBuffer[gPlane + dstIdx] = g * scale;
      outBuffer[bPlane + dstIdx] = b * scale;
    }
  }
}

const FULL_FRAME_CROP: NormalizedBox = { x1: 0, y1: 0, x2: 1, y2: 1 };

const GPU_PATCH_GATHER_NODE = '/model/decoder/GatherElements';
const GPU_PATCH_PROJ_INIT = '/model/decoder/decoder/integral/Identity_output_0';
const GPU_PATCH_PROJ_2D_NAME = '_gpu_proj_2d';
const GPU_PATCH_SQUEEZE_AXES_NAME = '_gpu_squeeze_axes';
const GPU_PATCH_GE_SLICE_NODE = '_gpu_ge_slice';
const GPU_PATCH_GE_SLICED_NAME = '_gpu_ge_sliced';
const GPU_PATCH_GE_STARTS_NAME = '_gpu_ge_starts';
const GPU_PATCH_GE_ENDS_NAME = '_gpu_ge_ends';
const GPU_PATCH_GE_AXES_NAME = '_gpu_ge_axes';

const PB_TEXT_ENCODER = new TextEncoder();
const PB_TEXT_DECODER = new TextDecoder();

interface PbFieldSlice {
  fieldNumber: number;
  wireType: number;
  rawStart: number;
  rawEnd: number;
  payloadStart: number;
  payloadEnd: number;
  varintValue: number;
}

function readPbVarint(buf: Uint8Array, offset: number, end: number): { value: number; next: number } | null {
  let result = 0n;
  let shift = 0n;
  let pos = offset;
  while (pos < end && shift < 70n) {
    const byte = buf[pos++] ?? 0;
    result |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      return { value: Number(result), next: pos };
    }
    shift += 7n;
  }
  return null;
}

function encodePbVarint(value: number | bigint): Uint8Array {
  let v = typeof value === 'bigint' ? value : BigInt(Math.max(0, Math.floor(value)));
  if (v < 0n) {
    // Two's complement 64-bit unsigned representation for negative int64 varint
    v = BigInt.asUintN(64, v);
  }
  const bytes: number[] = [];
  do {
    let byte = Number(v & 0x7fn);
    v >>= 7n;
    if (v !== 0n) byte |= 0x80;
    bytes.push(byte);
  } while (v !== 0n);
  return new Uint8Array(bytes);
}

function scanPbFields(buf: Uint8Array, start: number, end: number): PbFieldSlice[] | null {
  const fields: PbFieldSlice[] = [];
  let pos = start;
  while (pos < end) {
    const rawStart = pos;
    const tagRes = readPbVarint(buf, pos, end);
    if (!tagRes) return null;
    pos = tagRes.next;

    const fieldNumber = tagRes.value >>> 3;
    const wireType = tagRes.value & 7;
    if (fieldNumber <= 0) return null;

    if (wireType === 0) {
      const valRes = readPbVarint(buf, pos, end);
      if (!valRes) return null;
      pos = valRes.next;
      fields.push({
        fieldNumber,
        wireType,
        rawStart,
        rawEnd: pos,
        payloadStart: rawStart,
        payloadEnd: pos,
        varintValue: valRes.value,
      });
    } else if (wireType === 1) {
      if (pos + 8 > end) return null;
      pos += 8;
      fields.push({
        fieldNumber,
        wireType,
        rawStart,
        rawEnd: pos,
        payloadStart: pos - 8,
        payloadEnd: pos,
        varintValue: 0,
      });
    } else if (wireType === 2) {
      const lenRes = readPbVarint(buf, pos, end);
      if (!lenRes || lenRes.value < 0 || lenRes.next + lenRes.value > end) return null;
      const payloadStart = lenRes.next;
      const payloadEnd = payloadStart + lenRes.value;
      pos = payloadEnd;
      fields.push({
        fieldNumber,
        wireType,
        rawStart,
        rawEnd: pos,
        payloadStart,
        payloadEnd,
        varintValue: 0,
      });
    } else if (wireType === 5) {
      if (pos + 4 > end) return null;
      pos += 4;
      fields.push({
        fieldNumber,
        wireType,
        rawStart,
        rawEnd: pos,
        payloadStart: pos - 4,
        payloadEnd: pos,
        varintValue: 0,
      });
    } else {
      return null;
    }
  }
  return fields;
}

function concatUint8Arrays(chunks: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (let i = 0; i < chunks.length; i++) {
    total += chunks[i]?.byteLength ?? 0;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    if (!c || c.byteLength === 0) continue;
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

function encodePbVarintField(fieldNumber: number, value: number | bigint): Uint8Array {
  const tag = encodePbVarint((fieldNumber << 3) | 0);
  const val = encodePbVarint(value);
  return concatUint8Arrays([tag, val]);
}

function encodePbLengthDelimitedField(fieldNumber: number, payload: Uint8Array): Uint8Array {
  const tag = encodePbVarint((fieldNumber << 3) | 2);
  const len = encodePbVarint(payload.byteLength);
  return concatUint8Arrays([tag, len, payload]);
}

function encodePbStringField(fieldNumber: number, text: string): Uint8Array {
  return encodePbLengthDelimitedField(fieldNumber, PB_TEXT_ENCODER.encode(text));
}

function decodePbString(buf: Uint8Array, f: PbFieldSlice): string {
  return PB_TEXT_DECODER.decode(buf.subarray(f.payloadStart, f.payloadEnd));
}

function encodeInt64TensorProto(name: string, values: readonly bigint[]): Uint8Array {
  const rawBytes = new Uint8Array(values.length * 8);
  const view = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
  for (let i = 0; i < values.length; i++) {
    view.setBigInt64(i * 8, values[i] ?? 0n, true);
  }
  return concatUint8Arrays([
    encodePbVarintField(1, values.length), // dims: [values.length]
    encodePbVarintField(2, 7), // data_type: TensorProto.INT64 (7)
    encodePbStringField(8, name),
    encodePbLengthDelimitedField(9, rawBytes), // raw_data
  ]);
}

function encodeNodeProto(
  name: string,
  opType: string,
  inputs: readonly string[],
  outputs: readonly string[],
): Uint8Array {
  const chunks: Uint8Array[] = [];
  for (let i = 0; i < inputs.length; i++) {
    const inp = inputs[i];
    if (inp !== undefined) chunks.push(encodePbStringField(1, inp));
  }
  for (let i = 0; i < outputs.length; i++) {
    const out = outputs[i];
    if (out !== undefined) chunks.push(encodePbStringField(2, out));
  }
  chunks.push(encodePbStringField(3, name));
  chunks.push(encodePbStringField(4, opType));
  return concatUint8Arrays(chunks);
}

/**
 * In-memory lightweight ONNX protobuf wire-format patcher for WebGPU / DirectML
 * compatibility on DEIMv2-Wholebody34 (applied AFTER SHA-256 verification of the
 * untouched model bytes):
 * 1) Slices `/model/decoder/GatherElements` input 0 along axis 2 `[0:1]` so
 *    non-gather dims match indices `(1, 680, 1)`.
 * 2) Reshapes 1D RHS initializer `/model/decoder/decoder/integral/Identity_output_0`
 *    `[33]` -> `[33, 1]` (`_gpu_proj_2d`) and replaces the 3 `MatMul` nodes using it
 *    with `MatMul(..., _gpu_proj_2d)` + `Squeeze(..., [-1])`.
 */
export function patchDeimv2ForGpu(modelBytes: Uint8Array): Uint8Array {
  const modelFields = scanPbFields(modelBytes, 0, modelBytes.byteLength);
  if (!modelFields) return modelBytes;

  let graphFieldIdx = -1;
  for (let i = 0; i < modelFields.length; i++) {
    const f = modelFields[i];
    if (f && f.fieldNumber === 7 && f.wireType === 2) {
      graphFieldIdx = i;
      break;
    }
  }
  if (graphFieldIdx === -1) return modelBytes;

  const graphField = modelFields[graphFieldIdx]!;
  const graphFields = scanPbFields(modelBytes, graphField.payloadStart, graphField.payloadEnd);
  if (!graphFields) return modelBytes;

  // First pass: check idempotency and locate the 1D integral projection initializer
  let projInitSlice: PbFieldSlice | null = null;
  let projDim0 = 33;

  for (let i = 0; i < graphFields.length; i++) {
    const gf = graphFields[i];
    if (!gf || gf.wireType !== 2) continue;

    if (gf.fieldNumber === 5) {
      // TensorProto initializer
      const tf = scanPbFields(modelBytes, gf.payloadStart, gf.payloadEnd);
      if (!tf) continue;
      let initName = '';
      let firstDim: number | null = null;
      for (let j = 0; j < tf.length; j++) {
        const f = tf[j];
        if (!f) continue;
        if (f.fieldNumber === 8 && f.wireType === 2) {
          initName = decodePbString(modelBytes, f);
        } else if (f.fieldNumber === 1 && firstDim === null) {
          if (f.wireType === 0) {
            firstDim = f.varintValue;
          } else if (f.wireType === 2) {
            const packed = readPbVarint(modelBytes, f.payloadStart, f.payloadEnd);
            if (packed) firstDim = packed.value;
          }
        }
      }
      if (initName === GPU_PATCH_PROJ_2D_NAME) {
        return modelBytes; // Already patched
      }
      if (initName === GPU_PATCH_PROJ_INIT) {
        projInitSlice = gf;
        if (firstDim !== null && firstDim > 0) {
          projDim0 = firstDim;
        }
      }
    } else if (gf.fieldNumber === 1) {
      // NodeProto
      const nf = scanPbFields(modelBytes, gf.payloadStart, gf.payloadEnd);
      if (!nf) continue;
      for (let j = 0; j < nf.length; j++) {
        const f = nf[j];
        if (f && f.fieldNumber === 3 && f.wireType === 2) {
          if (decodePbString(modelBytes, f) === GPU_PATCH_GE_SLICE_NODE) {
            return modelBytes; // Already patched
          }
        }
      }
    }
  }

  // Second pass: rebuild GraphProto fields with patched GatherElements & integral MatMuls
  const newGraphChunks: Uint8Array[] = [];
  let projInitChunkIdx = -1;
  let unpatchedProjRefs = 0;
  let patchedGather = false;
  let patchedMatMuls = 0;

  for (let i = 0; i < graphFields.length; i++) {
    const gf = graphFields[i];
    if (!gf) continue;

    if (gf.fieldNumber !== 1 || gf.wireType !== 2) {
      if (gf === projInitSlice) {
        projInitChunkIdx = newGraphChunks.length;
      }
      newGraphChunks.push(modelBytes.subarray(gf.rawStart, gf.rawEnd));
      continue;
    }

    const nf = scanPbFields(modelBytes, gf.payloadStart, gf.payloadEnd);
    if (!nf) {
      newGraphChunks.push(modelBytes.subarray(gf.rawStart, gf.rawEnd));
      continue;
    }

    let nodeName = '';
    let opType = '';
    const inputs: string[] = [];
    const outputs: string[] = [];
    for (let j = 0; j < nf.length; j++) {
      const f = nf[j];
      if (!f || f.wireType !== 2) continue;
      if (f.fieldNumber === 1) inputs.push(decodePbString(modelBytes, f));
      else if (f.fieldNumber === 2) outputs.push(decodePbString(modelBytes, f));
      else if (f.fieldNumber === 3) nodeName = decodePbString(modelBytes, f);
      else if (f.fieldNumber === 4) opType = decodePbString(modelBytes, f);
    }

    // Patch 1: Slice input 0 of /model/decoder/GatherElements along axis 2 [0:1]
    if (
      opType === 'GatherElements' &&
      nodeName === GPU_PATCH_GATHER_NODE &&
      inputs.length >= 2 &&
      inputs[0] !== GPU_PATCH_GE_SLICED_NAME
    ) {
      const origInput0 = inputs[0]!;
      const sliceNode = encodeNodeProto(
        GPU_PATCH_GE_SLICE_NODE,
        'Slice',
        [origInput0, GPU_PATCH_GE_STARTS_NAME, GPU_PATCH_GE_ENDS_NAME, GPU_PATCH_GE_AXES_NAME],
        [GPU_PATCH_GE_SLICED_NAME],
      );
      newGraphChunks.push(encodePbLengthDelimitedField(1, sliceNode));

      const rewrittenNodeChunks: Uint8Array[] = [];
      let inputIdx = 0;
      for (let j = 0; j < nf.length; j++) {
        const f = nf[j];
        if (!f) continue;
        if (f.fieldNumber === 1 && f.wireType === 2) {
          if (inputIdx === 0) {
            rewrittenNodeChunks.push(encodePbStringField(1, GPU_PATCH_GE_SLICED_NAME));
          } else {
            rewrittenNodeChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
          }
          inputIdx++;
        } else {
          rewrittenNodeChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
        }
      }
      newGraphChunks.push(encodePbLengthDelimitedField(1, concatUint8Arrays(rewrittenNodeChunks)));
      patchedGather = true;
      continue;
    }

    // Patch 2: Replace 1D RHS integral MatMul with 2D MatMul + Squeeze(axes=[-1])
    if (
      opType === 'MatMul' &&
      projInitSlice !== null &&
      inputs.length >= 2 &&
      inputs[1] === GPU_PATCH_PROJ_INIT &&
      outputs.length >= 1
    ) {
      const origOut = outputs[0]!;
      const tmpOut = `${origOut}_2d`;

      const rewrittenNodeChunks: Uint8Array[] = [];
      let inputIdx = 0;
      let outputIdx = 0;
      for (let j = 0; j < nf.length; j++) {
        const f = nf[j];
        if (!f) continue;
        if (f.fieldNumber === 1 && f.wireType === 2) {
          if (inputIdx === 1) {
            rewrittenNodeChunks.push(encodePbStringField(1, GPU_PATCH_PROJ_2D_NAME));
          } else {
            rewrittenNodeChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
          }
          inputIdx++;
        } else if (f.fieldNumber === 2 && f.wireType === 2) {
          if (outputIdx === 0) {
            rewrittenNodeChunks.push(encodePbStringField(2, tmpOut));
          } else {
            rewrittenNodeChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
          }
          outputIdx++;
        } else {
          rewrittenNodeChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
        }
      }
      newGraphChunks.push(encodePbLengthDelimitedField(1, concatUint8Arrays(rewrittenNodeChunks)));

      const squeezeNode = encodeNodeProto(
        `${nodeName}_gpu_squeeze`,
        'Squeeze',
        [tmpOut, GPU_PATCH_SQUEEZE_AXES_NAME],
        [origOut],
      );
      newGraphChunks.push(encodePbLengthDelimitedField(1, squeezeNode));
      patchedMatMuls++;
      continue;
    }

    if (inputs.includes(GPU_PATCH_PROJ_INIT)) {
      unpatchedProjRefs++;
    }
    newGraphChunks.push(modelBytes.subarray(gf.rawStart, gf.rawEnd));
  }

  if (!patchedGather && patchedMatMuls === 0) {
    return modelBytes;
  }

  // Drop the now-unused 1D initializer when all references were rewritten to _gpu_proj_2d
  if (patchedMatMuls > 0 && unpatchedProjRefs === 0 && projInitChunkIdx !== -1) {
    newGraphChunks[projInitChunkIdx] = new Uint8Array(0);
  }

  // Append new helper initializers (field 5 in GraphProto)
  if (patchedGather) {
    newGraphChunks.push(
      encodePbLengthDelimitedField(5, encodeInt64TensorProto(GPU_PATCH_GE_STARTS_NAME, [0n])),
    );
    newGraphChunks.push(
      encodePbLengthDelimitedField(5, encodeInt64TensorProto(GPU_PATCH_GE_ENDS_NAME, [1n])),
    );
    newGraphChunks.push(
      encodePbLengthDelimitedField(5, encodeInt64TensorProto(GPU_PATCH_GE_AXES_NAME, [2n])),
    );
  }

  if (patchedMatMuls > 0 && projInitSlice !== null) {
    const origProjFields = scanPbFields(
      modelBytes,
      projInitSlice.payloadStart,
      projInitSlice.payloadEnd,
    );
    if (origProjFields) {
      const proj2dChunks: Uint8Array[] = [
        encodePbVarintField(1, projDim0),
        encodePbVarintField(1, 1),
        encodePbStringField(8, GPU_PATCH_PROJ_2D_NAME),
      ];
      for (let j = 0; j < origProjFields.length; j++) {
        const f = origProjFields[j];
        if (!f || f.fieldNumber === 1 || f.fieldNumber === 8) continue;
        proj2dChunks.push(modelBytes.subarray(f.rawStart, f.rawEnd));
      }
      newGraphChunks.push(encodePbLengthDelimitedField(5, concatUint8Arrays(proj2dChunks)));
      newGraphChunks.push(
        encodePbLengthDelimitedField(5, encodeInt64TensorProto(GPU_PATCH_SQUEEZE_AXES_NAME, [-1n])),
      );
    }
  }

  const newGraphPayload = concatUint8Arrays(newGraphChunks);
  const newModelChunks: Uint8Array[] = [];
  for (let i = 0; i < modelFields.length; i++) {
    const mf = modelFields[i];
    if (!mf) continue;
    if (i === graphFieldIdx) {
      newModelChunks.push(encodePbLengthDelimitedField(7, newGraphPayload));
    } else {
      newModelChunks.push(modelBytes.subarray(mf.rawStart, mf.rawEnd));
    }
  }
  return concatUint8Arrays(newModelChunks);
}

/**
 * Production ONNX Runtime Web backend for DEIMv2-Wholebody34 360-degree head/body detection.
 */
export class Deimv2OnnxDetector implements HeadDetectorBackend {
  private readonly spec: Deimv2ModelSpec;
  private session: ort.InferenceSession | null = null;
  private tier: ExecutionProviderTier = 'wasm-st';
  private imageInputName = 'images';
  private origSizeInputName: string | null = null;
  private origSizeInputType: 'int64' | 'float32' = 'int64';
  private inputWidth: number;
  private inputHeight: number;
  private inputBuffer: Float32Array | null = null;
  private verifiedModelBytes: Uint8Array | null = null;
  private isIsolated = false;
  /** Strict async mutex: onnxruntime-web forbids concurrent session.run() calls on one session */
  private inferenceQueue: Promise<unknown> = Promise.resolve();

  private enqueueExclusive<T>(task: () => Promise<T>): Promise<T> {
    const next = this.inferenceQueue.then(task, task);
    this.inferenceQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  constructor(spec?: Partial<Deimv2ModelSpec>) {
    this.spec = { ...DEFAULT_DEIMV2_MODEL_SPEC, ...spec };
    this.inputWidth = this.spec.inputWidth;
    this.inputHeight = this.spec.inputHeight;
  }

  public getTier(): ExecutionProviderTier {
    return this.tier;
  }

  public async init(): Promise<void> {
    if (this.session) return;

    // Resolve self-hosted ORT WASM paths to an absolute same-origin URL
    const baseHref =
      typeof document !== 'undefined' && document.baseURI
        ? document.baseURI
        : typeof globalThis.location !== 'undefined' && globalThis.location.href
          ? globalThis.location.href
          : null;
    ort.env.wasm.wasmPaths = baseHref
      ? new URL(this.spec.wasmPaths, baseHref).href
      : this.spec.wasmPaths;
    ort.env.wasm.simd = true;

    const isolated =
      typeof globalThis.crossOriginIsolated === 'boolean' && globalThis.crossOriginIsolated;
    const nav =
      typeof globalThis.navigator !== 'undefined'
        ? (globalThis.navigator as unknown as NavigatorWithGpu)
        : undefined;
    const cores = nav?.hardwareConcurrency ?? 4;

    // Set numThreads ONCE before the first InferenceSession.create (never latch 1 before trying WebGPU)
    ort.env.wasm.numThreads = isolated ? Math.min(4, Math.max(2, cores)) : 1;

    // Verify ORT JSEP WASM + MJS runtime assets via SHA-256 in browser/runtime mode
    if (!this.spec.modelBytes) {
      const fetcher = this.spec.fetchVerifiedAsset ?? fetchVerifiedAsset;
      const [verifiedWasmBuf] = await Promise.all([
        fetcher('ort/ort-wasm-simd-threaded.jsep.wasm'),
        fetcher('ort/ort-wasm-simd-threaded.jsep.mjs'),
      ]);
      ort.env.wasm.wasmBinary = new Uint8Array(verifiedWasmBuf);
    }

    const modelData = await this.loadModelBytes();
    this.verifiedModelBytes = modelData;
    this.isIsolated = isolated;

    // Execution provider ladder: WebGPU (in-memory GPU graph patch + 1-shot self-test) -> WASM-MT -> WASM-ST
    const webGpuAvailable = await this.hasWebGpuAdapter(nav);
    if (webGpuAvailable) {
      let gpuSession: ort.InferenceSession | null = null;
      try {
        // Patch ONLY in-memory AFTER SHA-256 verification; untouched modelData is kept for WASM fallback
        const gpuModelData = patchDeimv2ForGpu(modelData);
        gpuSession = await ort.InferenceSession.create(gpuModelData, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        this.inspectSessionInputs(gpuSession);
        this.inputBuffer = new Float32Array(3 * this.inputWidth * this.inputHeight);
        // Verify WebGPU JSEP kernels actually execute (some adapters pass create() but fail MatMul at run())
        await this.verifySessionExecution(gpuSession);
        this.session = gpuSession;
        this.tier = 'webgpu';
      } catch {
        if (gpuSession) {
          try {
            await gpuSession.release();
          } catch {
            // ignore cleanup failure
          }
        }
        this.session = null;
      }
    }

    if (!this.session) {
      await this.createWasmFallbackSession(modelData, isolated);
    }

    this.inspectSessionInputs(this.session!);
    if (!this.inputBuffer || this.inputBuffer.length !== 3 * this.inputWidth * this.inputHeight) {
      this.inputBuffer = new Float32Array(3 * this.inputWidth * this.inputHeight);
    }
  }

  private async createWasmFallbackSession(modelData: Uint8Array, isolated: boolean): Promise<void> {
    if (isolated) {
      try {
        this.session = await ort.InferenceSession.create(modelData, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        this.tier = 'wasm-mt';
        return;
      } catch {
        this.session = null;
      }
    }

    ort.env.wasm.numThreads = 1;
    try {
      this.session = await ort.InferenceSession.create(modelData, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.tier = 'wasm-st';
    } catch (err) {
      throw new AppError('ERR_ASSET_FETCH_FAILED', { cause: err });
    }
  }

  private async verifySessionExecution(session: ort.InferenceSession): Promise<void> {
    const dummyInput = new Float32Array(3 * this.inputWidth * this.inputHeight);
    const feeds: Record<string, ort.Tensor> = {
      [this.imageInputName]: new ort.Tensor('float32', dummyInput, [
        1,
        3,
        this.inputHeight,
        this.inputWidth,
      ]),
    };
    if (this.origSizeInputName) {
      feeds[this.origSizeInputName] =
        this.origSizeInputType === 'int64'
          ? new ort.Tensor(
              'int64',
              BigInt64Array.from([BigInt(this.inputWidth), BigInt(this.inputHeight)]),
              [1, 2],
            )
          : new ort.Tensor('float32', new Float32Array([this.inputWidth, this.inputHeight]), [
              1,
              2,
            ]);
    }
    let out: ort.InferenceSession.ReturnType | null = null;
    try {
      out = await session.run(feeds);
    } finally {
      if (out) {
        for (const v of Object.values(out)) {
          if (v && typeof (v as ort.Tensor).dispose === 'function') {
            (v as ort.Tensor).dispose();
          }
        }
      }
      for (const f of Object.values(feeds)) {
        if (typeof f.dispose === 'function') {
          f.dispose();
        }
      }
    }
  }

  public async detect(frame: FrameInput, options?: DetectOptions): Promise<Detection[]> {
    return this.enqueueExclusive(() => this.detectWithAdaptiveTilingInternal(frame, options));
  }

  /**
   * Runs full-frame inference and adaptively triggers 2x2 overlap ROI tiling + WBF
   * when `enableSportsTiling` is enabled or when small/distant heads are detected.
   */
  public async detectWithAdaptiveTiling(
    frame: FrameInput,
    options?: DetectOptions,
  ): Promise<Detection[]> {
    return this.enqueueExclusive(() => this.detectWithAdaptiveTilingInternal(frame, options));
  }

  private async detectWithAdaptiveTilingInternal(
    frame: FrameInput,
    options?: DetectOptions,
  ): Promise<Detection[]> {
    const scoreThresh =
      options?.scoreThreshold ??
      (options?.sensitivity === 'sports_high'
        ? TRACKING_CONFIG.HIGH_SENSITIVITY_LOW_CONF
        : TRACKING_CONFIG.LOW_CONF_THRESHOLD);

    const globalDets = await this.runCropInference(frame, FULL_FRAME_CROP, scoreThresh);

    let minHeadWidthRatio = 1.0;
    for (let i = 0; i < globalDets.length; i++) {
      const d = globalDets[i];
      if (!d || d.source === 'body_prior') continue;
      const w = d.x2 - d.x1;
      if (w < minHeadWidthRatio) minHeadWidthRatio = w;
    }

    const shouldTile =
      options?.enableSportsTiling === true ||
      minHeadWidthRatio < TRACKING_CONFIG.SMALL_HEAD_TILING_RATIO ||
      (options?.prevMinHeadWidthRatio !== undefined &&
        options.prevMinHeadWidthRatio < TRACKING_CONFIG.SMALL_HEAD_TILING_RATIO);

    let finalDets: Detection[];
    if (!shouldTile) {
      finalDets = globalDets;
    } else {
      const tiles = generateOverlapTiles2x2(0.15);
      const combined: Detection[] = [...globalDets];

      for (let i = 0; i < tiles.length; i++) {
        const tile = tiles[i];
        if (!tile) continue;
        const tileDets = await this.runCropInference(frame, tile, scoreThresh);
        for (let j = 0; j < tileDets.length; j++) {
          const td = tileDets[j];
          if (!td) continue;
          if (!isTileCandidateValid(tile, td.x1, td.y1, td.x2, td.y2)) continue;
          combined.push(mapTileBoxToGlobal(td, tile));
        }
      }

      finalDets = weightedBoxesFusion(combined, TRACKING_CONFIG.NMS_IOU_THRESHOLD, scoreThresh);
    }

    // Attach 16-bin HSV color histograms for tracking & bidirectional tracklet stitching
    const attachHist = options?.computeColorHistograms !== false;
    if (attachHist && frame.width > 0 && frame.height > 0) {
      for (let i = 0; i < finalDets.length; i++) {
        const d = finalDets[i];
        if (!d) continue;
        d.colorHist = computeColorHistogram16(frame.rgba, frame.width, frame.height, d);
      }
    }

    return finalDets;
  }

  public async dispose(): Promise<void> {
    const active = this.session;
    this.session = null;
    if (this.inputBuffer) {
      this.inputBuffer.fill(0);
    }
    this.inputBuffer = null;
    this.verifiedModelBytes = null;
    if (active) {
      await active.release();
    }
  }

  private async loadModelBytes(): Promise<Uint8Array> {
    if (this.spec.modelBytes) {
      return this.spec.modelBytes instanceof Uint8Array
        ? this.spec.modelBytes
        : new Uint8Array(this.spec.modelBytes);
    }
    const fetcher = this.spec.fetchVerifiedAsset ?? fetchVerifiedAsset;
    const keyOrUrl = ASSET_INTEGRITY[this.spec.modelAssetKey]
      ? this.spec.modelAssetKey
      : this.spec.modelUrl;
    const buf = await fetcher(keyOrUrl);
    return new Uint8Array(buf);
  }

  private async hasWebGpuAdapter(nav: NavigatorWithGpu | undefined): Promise<boolean> {
    if (!nav?.gpu || typeof nav.gpu.requestAdapter !== 'function') return false;
    try {
      const adapter = await nav.gpu.requestAdapter();
      return adapter !== null && adapter !== undefined;
    } catch {
      return false;
    }
  }

  private inspectSessionInputs(session: ort.InferenceSession): void {
    const names = session.inputNames;
    if (names.length > 0) {
      if (this.spec.inputName && names.includes(this.spec.inputName)) {
        this.imageInputName = this.spec.inputName;
      } else {
        this.imageInputName = names[0] ?? 'images';
      }
    }

    const metaList = session.inputMetadata;
    for (let i = 0; i < metaList.length; i++) {
      const meta = metaList[i];
      const name = names[i];
      if (!meta || !name || !meta.isTensor) continue;

      if (name === this.imageInputName && meta.shape.length === 4) {
        const hDim = meta.shape[2];
        const wDim = meta.shape[3];
        if (typeof hDim === 'number' && hDim > 0) {
          this.inputHeight = hDim;
        }
        if (typeof wDim === 'number' && wDim > 0) {
          this.inputWidth = wDim;
        }
      } else if (name !== this.imageInputName && meta.shape.length === 2 && meta.shape[1] === 2) {
        this.origSizeInputName = name;
        this.origSizeInputType = meta.type === 'float32' ? 'float32' : 'int64';
      }
    }
  }

  private async runCropInference(
    frame: FrameInput,
    crop: NormalizedBox,
    scoreThreshold: number,
  ): Promise<Detection[]> {
    if (!this.session || !this.inputBuffer) {
      throw new AppError('ERR_ASSET_FETCH_FAILED', {
        userMessage: 'AI detector is not initialized.',
      });
    }

    preprocessRgbaCropToChw(
      frame.rgba,
      frame.width,
      frame.height,
      crop,
      this.inputWidth,
      this.inputHeight,
      this.spec.inputRange,
      this.spec.channelOrder,
      this.inputBuffer,
    );

    const feeds: Record<string, ort.Tensor> = {
      [this.imageInputName]: new ort.Tensor('float32', this.inputBuffer, [
        1,
        3,
        this.inputHeight,
        this.inputWidth,
      ]),
    };

    if (this.origSizeInputName) {
      if (this.origSizeInputType === 'int64') {
        feeds[this.origSizeInputName] = new ort.Tensor(
          'int64',
          BigInt64Array.from([BigInt(this.inputWidth), BigInt(this.inputHeight)]),
          [1, 2],
        );
      } else {
        feeds[this.origSizeInputName] = new ort.Tensor(
          'float32',
          new Float32Array([this.inputWidth, this.inputHeight]),
          [1, 2],
        );
      }
    }

    let rawResults: ort.InferenceSession.ReturnType | null = null;
    const views: Record<string, RawTensorView> = {};

    try {
      try {
        rawResults = await this.session.run(feeds);
      } catch (runErr) {
        // Mid-job WebGPU device.lost / JSEP kernel failure: seamlessly degrade to WASM and retry once
        if (this.tier === 'webgpu' && this.verifiedModelBytes) {
          const failedSession = this.session;
          this.session = null;
          try {
            await failedSession.release();
          } catch {
            // ignore
          }
          await this.createWasmFallbackSession(this.verifiedModelBytes, this.isIsolated);
          this.inspectSessionInputs(this.session!);
          rawResults = await this.session!.run(feeds);
        } else {
          throw new AppError('ERR_AI_INFERENCE_FAILED', { cause: runErr });
        }
      }

      for (const [name, value] of Object.entries(rawResults)) {
        if (!value || !('dims' in value)) continue;
        const tensorVal = value as ort.Tensor;
        const data =
          typeof tensorVal.getData === 'function'
            ? await tensorVal.getData(true)
            : tensorVal.data;
        views[name] = {
          data: data as ArrayLike<number | bigint>,
          dims: tensorVal.dims,
        };
      }

      return parseDeimv2Output(views, {
        inputWidth: this.inputWidth,
        inputHeight: this.inputHeight,
        minScore: scoreThreshold,
        minBodyScore: scoreThreshold,
        rowLayout: this.spec.rowLayout,
        coordSpace: this.spec.coordSpace,
        includeBodyPriors: true,
      });
    } finally {
      if (rawResults) {
        for (const value of Object.values(rawResults)) {
          if (value && typeof (value as ort.Tensor).dispose === 'function') {
            (value as ort.Tensor).dispose();
          }
        }
      }
      for (const feed of Object.values(feeds)) {
        if (typeof feed.dispose === 'function') {
          feed.dispose();
        }
      }
    }
  }
}
