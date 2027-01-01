import { TRACKING_CONFIG } from '../config/constants.ts';
import type {
  CameraAffine,
  Detection,
  NormalizedBox,
  SensitivityMode,
  Tracklet,
  TrackObservation,
} from '../types/domain.ts';
import { warpBoxByAffine } from './cmcOpticalFlow.ts';
import { computeBoxIoU } from './deimv2Detector.ts';

const MIN_DT_SEC = 0.001;
const MAX_DT_SEC = 0.25;
const DEFAULT_DT_SEC = 1 / 30;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface CenterSizeBox {
  cx: number;
  cy: number;
  w: number;
  h: number;
}

export function normalizedBoxToCenterSize(box: NormalizedBox): CenterSizeBox {
  const w = Math.max(1e-4, box.x2 - box.x1);
  const h = Math.max(1e-4, box.y2 - box.y1);
  return {
    cx: 0.5 * (box.x1 + box.x2),
    cy: 0.5 * (box.y1 + box.y2),
    w,
    h,
  };
}

export function centerSizeToNormalizedBox(box: CenterSizeBox): NormalizedBox {
  const hw = 0.5 * box.w;
  const hh = 0.5 * box.h;
  return {
    x1: box.cx - hw,
    y1: box.cy - hh,
    x2: box.cx + hw,
    y2: box.cy + hh,
  };
}

/** Computes Distance-IoU in [-1, 1] between two boxes. */
export function computeDIoU(a: NormalizedBox, b: NormalizedBox): number {
  const iou = computeBoxIoU(a, b);
  const acx = 0.5 * (a.x1 + a.x2);
  const acy = 0.5 * (a.y1 + a.y2);
  const bcx = 0.5 * (b.x1 + b.x2);
  const bcy = 0.5 * (b.y1 + b.y2);

  const dx = acx - bcx;
  const dy = acy - bcy;
  const rhoSq = dx * dx + dy * dy;

  const ex1 = a.x1 < b.x1 ? a.x1 : b.x1;
  const ey1 = a.y1 < b.y1 ? a.y1 : b.y1;
  const ex2 = a.x2 > b.x2 ? a.x2 : b.x2;
  const ey2 = a.y2 > b.y2 ? a.y2 : b.y2;

  const ew = Math.max(0, ex2 - ex1);
  const eh = Math.max(0, ey2 - ey1);
  const cSq = ew * ew + eh * eh;
  if (cSq <= 1e-12) return iou;
  return iou - rhoSq / cSq;
}

/**
 * Fast small-head sports association cost:
 *   0.6 * (1 - DIoU) + 0.4 * min(1, centerDist / (2.5 * max(w, h)))
 */
export function computeSmallHeadAssociationCost(
  trackBox: NormalizedBox,
  detBox: NormalizedBox,
): number {
  const diou = computeDIoU(trackBox, detBox);
  const tcx = 0.5 * (trackBox.x1 + trackBox.x2);
  const tcy = 0.5 * (trackBox.y1 + trackBox.y2);
  const dcx = 0.5 * (detBox.x1 + detBox.x2);
  const dcy = 0.5 * (detBox.y1 + detBox.y2);

  const centerDist = Math.hypot(tcx - dcx, tcy - dcy);
  const refW = Math.max(trackBox.x2 - trackBox.x1, detBox.x2 - detBox.x1);
  const refH = Math.max(trackBox.y2 - trackBox.y1, detBox.y2 - detBox.y1);
  const maxDim = Math.max(refW, refH, 1e-4);

  const normDist = Math.min(1, centerDist / (2.5 * maxDim));
  return 0.6 * (1 - diou) + 0.4 * normDist;
}

export interface LinearAssignmentResult {
  matches: Array<[number, number]>;
  unmatchedRows: number[];
  unmatchedCols: number[];
}

/**
 * Exact Hungarian (Kuhn-Munkres / Jonker-Volgenant potential) solver for
 * rectangular cost matrices with maximum feasible cost gating.
 */
export function linearAssignment(
  costMatrix: readonly (readonly number[] | Float64Array)[],
  maxCost: number,
): LinearAssignmentResult {
  const numRows = costMatrix.length;
  if (numRows === 0) {
    return { matches: [], unmatchedRows: [], unmatchedCols: [] };
  }
  const numCols = costMatrix[0]?.length ?? 0;
  if (numCols === 0) {
    const unmatchedRows: number[] = [];
    for (let r = 0; r < numRows; r++) unmatchedRows.push(r);
    return { matches: [], unmatchedRows, unmatchedCols: [] };
  }

  // Ensure n <= m by transposing if numRows > numCols
  const transposed = numRows > numCols;
  const n = transposed ? numCols : numRows;
  const m = transposed ? numRows : numCols;

  const bigCost = Math.max(1e6, Math.abs(maxCost) * 1e4 + 1e6);

  // Build 1-indexed padded cost matrix (n rows x m cols)
  const a = new Float64Array((n + 1) * (m + 1));
  const stride = m + 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const r = transposed ? j - 1 : i - 1;
      const c = transposed ? i - 1 : j - 1;
      const raw = costMatrix[r]?.[c] ?? Number.POSITIVE_INFINITY;
      const feasible = Number.isFinite(raw) && raw <= maxCost;
      a[i * stride + j] = feasible ? raw : bigCost;
    }
  }

  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1);
  const way = new Int32Array(m + 1);
  const minv = new Float64Array(m + 1);
  const used = new Uint8Array(m + 1);

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    minv.fill(Number.POSITIVE_INFINITY);
    used.fill(0);

    do {
      used[j0] = 1;
      const i0 = p[j0] ?? 0;
      let delta = Number.POSITIVE_INFINITY;
      let j1 = 0;
      const rowOff = i0 * stride;
      const ui0 = u[i0] ?? 0;

      for (let j = 1; j <= m; j++) {
        if (used[j] === 0) {
          const cur = (a[rowOff + j] ?? bigCost) - ui0 - (v[j] ?? 0);
          if (cur < (minv[j] ?? Number.POSITIVE_INFINITY)) {
            minv[j] = cur;
            way[j] = j0;
          }
          const mv = minv[j] ?? Number.POSITIVE_INFINITY;
          if (mv < delta) {
            delta = mv;
            j1 = j;
          }
        }
      }

      for (let j = 0; j <= m; j++) {
        if (used[j] !== 0) {
          const pj = p[j] ?? 0;
          u[pj] = (u[pj] ?? 0) + delta;
          v[j] = (v[j] ?? 0) - delta;
        } else {
          minv[j] = (minv[j] ?? Number.POSITIVE_INFINITY) - delta;
        }
      }
      j0 = j1;
    } while ((p[j0] ?? 0) !== 0);

    do {
      const j1 = way[j0] ?? 0;
      p[j0] = p[j1] ?? 0;
      j0 = j1;
    } while (j0 !== 0);
  }

  const matchedRowFlags = new Uint8Array(numRows);
  const matchedColFlags = new Uint8Array(numCols);
  const matches: Array<[number, number]> = [];

  for (let j = 1; j <= m; j++) {
    const i = p[j] ?? 0;
    if (i === 0) continue;
    const origRow = transposed ? j - 1 : i - 1;
    const origCol = transposed ? i - 1 : j - 1;
    const origCost = costMatrix[origRow]?.[origCol] ?? Number.POSITIVE_INFINITY;
    if (Number.isFinite(origCost) && origCost <= maxCost) {
      matches.push([origRow, origCol]);
      matchedRowFlags[origRow] = 1;
      matchedColFlags[origCol] = 1;
    }
  }

  matches.sort((m1, m2) => m1[0] - m2[0]);

  const unmatchedRows: number[] = [];
  for (let r = 0; r < numRows; r++) {
    if (matchedRowFlags[r] === 0) unmatchedRows.push(r);
  }
  const unmatchedCols: number[] = [];
  for (let c = 0; c < numCols; c++) {
    if (matchedColFlags[c] === 0) unmatchedCols.push(c);
  }

  return { matches, unmatchedRows, unmatchedCols };
}

/** Inverts a 4x4 matrix via Gaussian elimination with partial pivoting. */
function invert4x4(m: Float64Array): Float64Array | null {
  const aug = new Float64Array(32); // 4 rows x 8 cols
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      aug[r * 8 + c] = m[r * 4 + c] ?? 0;
      aug[r * 8 + 4 + c] = r === c ? 1 : 0;
    }
  }

  for (let col = 0; col < 4; col++) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col * 8 + col] ?? 0);
    for (let r = col + 1; r < 4; r++) {
      const val = Math.abs(aug[r * 8 + col] ?? 0);
      if (val > pivotAbs) {
        pivotAbs = val;
        pivotRow = r;
      }
    }
    if (pivotAbs < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = 0; c < 8; c++) {
        const tmp = aug[col * 8 + c] ?? 0;
        aug[col * 8 + c] = aug[pivotRow * 8 + c] ?? 0;
        aug[pivotRow * 8 + c] = tmp;
      }
    }

    const invPivot = 1 / (aug[col * 8 + col] ?? 1);
    for (let c = 0; c < 8; c++) {
      aug[col * 8 + c] = (aug[col * 8 + c] ?? 0) * invPivot;
    }

    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const factor = aug[r * 8 + col] ?? 0;
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = 0; c < 8; c++) {
        aug[r * 8 + c] = (aug[r * 8 + c] ?? 0) - factor * (aug[col * 8 + c] ?? 0);
      }
    }
  }

  const inv = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      inv[r * 4 + c] = aug[r * 8 + 4 + c] ?? 0;
    }
  }
  return inv;
}

/**
 * VFR-aware 8D Noise-Scale-Adaptive (NSA) Kalman Filter for head tracking.
 * State vector: [cx, cy, a, h, vx, vy, va, vh] where a = w / h.
 * Uses exact continuous white-noise acceleration (CWNA) Q(dt) and F(dt)
 * computed from true microsecond PTS deltas.
 */
export class VfrNsaKalmanFilter {
  /** State [cx, cy, a, h, vx, vy, va, vh] */
  public readonly x: Float64Array;
  /** 8x8 covariance matrix (row-major) */
  public readonly P: Float64Array;

  constructor(initialBox: CenterSizeBox) {
    const h = Math.max(1e-3, initialBox.h);
    const a = clamp(initialBox.w / h, 0.25, 4.0);

    this.x = new Float64Array([initialBox.cx, initialBox.cy, a, h, 0, 0, 0, 0]);
    this.P = new Float64Array(64);

    // Initial uncertainty: tight on position, wide on unknown initial sports velocity
    const posStd = Math.max(0.05 * h, 0.004);
    const velStd = Math.max(4.0 * h, 0.35);
    const diag = [
      posStd * posStd,
      posStd * posStd,
      0.04,
      posStd * posStd,
      velStd * velStd,
      velStd * velStd,
      0.25,
      (0.8 * h) * (0.8 * h),
    ];
    for (let i = 0; i < 8; i++) {
      this.P[i * 8 + i] = diag[i] ?? 1e-4;
    }
  }

  /** Computes VFR delta-time in seconds from microsecond PTS timestamps. */
  public static computeDtSec(ptsUs: number, prevPtsUs: number): number {
    return clamp((ptsUs - prevPtsUs) / 1e6, MIN_DT_SEC, MAX_DT_SEC);
  }

  /**
   * Predicts state & covariance forward by real VFR `dtSec` seconds.
   * When `isCoasting` is true, gently damps size/aspect velocities to prevent blowup.
   */
  public predict(dtSec: number, isCoasting = false): void {
    const dt = clamp(dtSec, MIN_DT_SEC, MAX_DT_SEC);
    const x = this.x;
    const P = this.P;

    const dampSize = isCoasting ? 0.85 : 1.0;

    // 1. State prediction x' = F(dt) * x
    x[0] = (x[0] ?? 0) + dt * (x[4] ?? 0);
    x[1] = (x[1] ?? 0) + dt * (x[5] ?? 0);
    x[2] = clamp((x[2] ?? 1) + dt * (x[6] ?? 0), 0.25, 4.0);
    x[3] = clamp((x[3] ?? 0.05) + dt * (x[7] ?? 0), 1e-3, 1.5);
    x[6] = (x[6] ?? 0) * dampSize;
    x[7] = (x[7] ?? 0) * dampSize;

    // 2. Covariance prediction P' = F * P * F^T + Q(dt)
    // Exploiting block-sparse F where F = I + dt * E_{pos, vel} (with dampSize on va, vh)
    const fDiag = [1, 1, 1, 1, 1, 1, dampSize, dampSize];
    const tmp = new Float64Array(64);

    // tmp = F * P
    for (let r = 0; r < 8; r++) {
      const rOff = r * 8;
      if (r < 4) {
        const vOff = (r + 4) * 8;
        for (let c = 0; c < 8; c++) {
          tmp[rOff + c] = (P[rOff + c] ?? 0) + dt * (P[vOff + c] ?? 0);
        }
      } else {
        const fd = fDiag[r] ?? 1;
        for (let c = 0; c < 8; c++) {
          tmp[rOff + c] = fd * (P[rOff + c] ?? 0);
        }
      }
    }

    // P = tmp * F^T
    for (let r = 0; r < 8; r++) {
      const rOff = r * 8;
      for (let c = 0; c < 8; c++) {
        if (c < 4) {
          P[rOff + c] = (tmp[rOff + c] ?? 0) + dt * (tmp[rOff + c + 4] ?? 0);
        } else {
          P[rOff + c] = (tmp[rOff + c] ?? 0) * (fDiag[c] ?? 1);
        }
      }
    }

    // 3. Add VFR-exact continuous white-noise acceleration process noise Q(dt)
    const hRef = Math.max(x[3] ?? 0.05, 0.03);
    const sigPosAcc = 12.0 * hRef; // Allows fast sports turns & sprints
    const sigAspAcc = 0.6;
    const sigHAcc = 3.5 * hRef;

    const qSpectral = [
      sigPosAcc * sigPosAcc,
      sigPosAcc * sigPosAcc,
      sigAspAcc * sigAspAcc,
      sigHAcc * sigHAcc,
    ];

    const dt2 = dt * dt;
    const dt3Over3 = (dt2 * dt) / 3;
    const dt2Over2 = dt2 * 0.5;

    for (let i = 0; i < 4; i++) {
      const q = qSpectral[i] ?? 1e-4;
      const pIdx = i * 8 + i;
      const vIdx = (i + 4) * 8 + (i + 4);
      const pvIdx = i * 8 + (i + 4);
      const vpIdx = (i + 4) * 8 + i;

      P[pIdx] = (P[pIdx] ?? 0) + q * dt3Over3;
      P[vIdx] = (P[vIdx] ?? 0) + q * dt;
      P[pvIdx] = (P[pvIdx] ?? 0) + q * dt2Over2;
      P[vpIdx] = (P[vpIdx] ?? 0) + q * dt2Over2;
    }
  }

  /**
   * Warps the predicted Kalman state by Camera Motion Compensation (2x3 affine)
   * before measurement association.
   */
  public applyCameraAffine(affine: Float32Array): void {
    const box = this.getBox();
    const warped = warpBoxByAffine(box, affine);

    const newH = clamp(warped.h, 1e-3, 1.5);
    const newA = clamp(warped.w / newH, 0.25, 4.0);
    this.x[0] = warped.cx;
    this.x[1] = warped.cy;
    this.x[2] = newA;
    this.x[3] = newH;

    // Rotate/scale translational velocity vector into the new camera frame
    const a = affine[0] ?? 1;
    const b = affine[1] ?? 0;
    const c = affine[3] ?? 0;
    const d = affine[4] ?? 1;
    const vx = this.x[4] ?? 0;
    const vy = this.x[5] ?? 0;
    this.x[4] = a * vx + b * vy;
    this.x[5] = c * vx + d * vy;
  }

  /**
   * NSA-Kalman measurement update where measurement covariance R is scaled by
   * `(1 - conf)` so high-confidence detections tighten tracking while low-confidence
   * / `body_prior` observations resist noisy jitter.
   */
  public update(measBox: CenterSizeBox, conf: number): void {
    const x = this.x;
    const P = this.P;

    const mh = Math.max(1e-3, measBox.h);
    const ma = clamp(measBox.w / mh, 0.25, 4.0);
    const z = [measBox.cx, measBox.cy, ma, mh];

    // Innovation y = z - H * x (H selects first 4 elements)
    const y = [
      (z[0] ?? 0) - (x[0] ?? 0),
      (z[1] ?? 0) - (x[1] ?? 0),
      (z[2] ?? 1) - (x[2] ?? 1),
      (z[3] ?? 0.05) - (x[3] ?? 0.05),
    ];

    // NSA measurement noise diagonal R(conf)
    const nsaScale = Math.max(0.05, 1.0 - clamp(conf, 0, 1));
    const hRef = Math.max(x[3] ?? 0.05, mh, 0.02);
    const basePosStd = 0.06 * hRef;
    const baseAspStd = 0.08;
    const baseHStd = 0.06 * hRef;

    const rDiag = [
      basePosStd * basePosStd * nsaScale,
      basePosStd * basePosStd * nsaScale,
      baseAspStd * baseAspStd * nsaScale,
      baseHStd * baseHStd * nsaScale,
    ];

    // Innovation covariance S = H * P * H^T + R (top-left 4x4 of P + R)
    const S = new Float64Array(16);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        S[r * 4 + c] = (P[r * 8 + c] ?? 0) + (r === c ? (rDiag[r] ?? 0) : 0);
      }
    }

    const sInv = invert4x4(S);
    if (!sInv) return;

    // Kalman gain K = P * H^T * S^-1 (8x4, since P*H^T is the first 4 cols of P)
    const K = new Float64Array(32);
    for (let r = 0; r < 8; r++) {
      const pRow = r * 8;
      const kRow = r * 4;
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
          sum += (P[pRow + k] ?? 0) * (sInv[k * 4 + c] ?? 0);
        }
        K[kRow + c] = sum;
      }
    }

    // State update x = x + K * y
    for (let r = 0; r < 8; r++) {
      const kRow = r * 4;
      let delta = 0;
      for (let c = 0; c < 4; c++) {
        delta += (K[kRow + c] ?? 0) * (y[c] ?? 0);
      }
      x[r] = (x[r] ?? 0) + delta;
    }
    x[2] = clamp(x[2] ?? 1, 0.25, 4.0);
    x[3] = clamp(x[3] ?? 0.05, 1e-3, 1.5);

    // Joseph-form covariance update P = (I - K*H) * P * (I - K*H)^T + K * R * K^T
    // Guarantees numerical symmetry and positive semi-definiteness
    const IKH = new Float64Array(64);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const kh = c < 4 ? (K[r * 4 + c] ?? 0) : 0;
        IKH[r * 8 + c] = (r === c ? 1 : 0) - kh;
      }
    }

    const tmp = new Float64Array(64);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        let sum = 0;
        for (let k = 0; k < 8; k++) {
          sum += (IKH[r * 8 + k] ?? 0) * (P[k * 8 + c] ?? 0);
        }
        tmp[r * 8 + c] = sum;
      }
    }

    const newP = new Float64Array(64);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        let sum = 0;
        for (let k = 0; k < 8; k++) {
          sum += (tmp[r * 8 + k] ?? 0) * (IKH[c * 8 + k] ?? 0);
        }
        // + K * R * K^T
        for (let k = 0; k < 4; k++) {
          sum += (K[r * 4 + k] ?? 0) * (rDiag[k] ?? 0) * (K[c * 4 + k] ?? 0);
        }
        newP[r * 8 + c] = sum;
      }
    }

    // Enforce exact symmetry
    for (let r = 0; r < 8; r++) {
      for (let c = r; c < 8; c++) {
        const sym = 0.5 * ((newP[r * 8 + c] ?? 0) + (newP[c * 8 + r] ?? 0));
        P[r * 8 + c] = sym;
        P[c * 8 + r] = sym;
      }
    }
  }

  public getBox(): CenterSizeBox {
    const h = clamp(this.x[3] ?? 0.05, 1e-3, 1.5);
    const a = clamp(this.x[2] ?? 1, 0.25, 4.0);
    return {
      cx: this.x[0] ?? 0.5,
      cy: this.x[1] ?? 0.5,
      w: a * h,
      h,
    };
  }

  public getNormalizedBox(): NormalizedBox {
    return centerSizeToNormalizedBox(this.getBox());
  }

  public getVelocity(): { vx: number; vy: number } {
    return {
      vx: this.x[4] ?? 0,
      vy: this.x[5] ?? 0,
    };
  }
}

export interface ByteTrackConfig {
  sensitivity?: SensitivityMode;
  highConfThreshold?: number;
  lowConfThreshold?: number;
  stage1MaxCost?: number;
  stage2MaxCost?: number;
  maxLostSec?: number;
}

export interface FrameTrackUpdate extends TrackObservation {
  trackId: number;
  sceneId: number;
}

interface InternalTrack {
  id: number;
  sceneId: number;
  kf: VfrNsaKalmanFilter;
  state: 'active' | 'lost';
  lostSec: number;
  observations: TrackObservation[];
  avgColorHist?: Float32Array;
}

function updateEmaHistogram(
  prev: Float32Array | undefined,
  curr: Float32Array | undefined,
): Float32Array | undefined {
  if (!curr) return prev;
  if (!prev) return new Float32Array(curr);

  const n = Math.min(prev.length, curr.length);
  const out = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = 0.85 * (prev[i] ?? 0) + 0.15 * (curr[i] ?? 0);
    out[i] = v;
    sum += v;
  }
  if (sum > 1e-12) {
    const inv = 1 / sum;
    for (let i = 0; i < n; i++) {
      out[i] = (out[i] ?? 0) * inv;
    }
  }
  return out;
}

/**
 * VFR-aware 2-Stage ByteTrack Multi-Object Tracker with CMC warping,
 * fast small-head DIoU+center cost, NSA-Kalman filtering, coasting,
 * immediate scene-cut track reset, and Tracklet collection.
 */
export class ByteTrackTracker {
  private readonly highConfThresh: number;
  private readonly lowConfThresh: number;
  private readonly stage1MaxCost: number;
  private readonly stage2MaxCost: number;
  private readonly maxLostSec: number;

  private nextTrackId = 1;
  private currentSceneId = 0;
  private prevPtsUs: number | null = null;

  private tracks: InternalTrack[] = [];
  private completedTracklets: Tracklet[] = [];

  constructor(config: ByteTrackConfig = {}) {
    const isHighSens = config.sensitivity === 'sports_high';
    this.highConfThresh =
      config.highConfThreshold ??
      (isHighSens
        ? TRACKING_CONFIG.HIGH_SENSITIVITY_HIGH_CONF
        : TRACKING_CONFIG.HIGH_CONF_THRESHOLD);
    this.lowConfThresh =
      config.lowConfThreshold ??
      (isHighSens
        ? TRACKING_CONFIG.HIGH_SENSITIVITY_LOW_CONF
        : TRACKING_CONFIG.LOW_CONF_THRESHOLD);
    this.stage1MaxCost = config.stage1MaxCost ?? 1.15;
    this.stage2MaxCost = config.stage2MaxCost ?? 0.95;
    this.maxLostSec = config.maxLostSec ?? TRACKING_CONFIG.MAX_LOST_SEC;
  }

  public getSceneId(): number {
    return this.currentSceneId;
  }

  public getActiveTrackCount(): number {
    let count = 0;
    for (let i = 0; i < this.tracks.length; i++) {
      if (this.tracks[i]?.state === 'active') count++;
    }
    return count;
  }

  /**
   * Processes one video frame's detections and optional camera motion / scene-cut info.
   * Returns all matched observations on this frame.
   */
  public update(
    frameIndex: number,
    ptsUs: number,
    detections: readonly Detection[],
    cameraAffine?: CameraAffine,
  ): FrameTrackUpdate[] {
    const dt =
      this.prevPtsUs === null
        ? DEFAULT_DT_SEC
        : VfrNsaKalmanFilter.computeDtSec(ptsUs, this.prevPtsUs);
    this.prevPtsUs = ptsUs;

    // 1. Immediate track reset on scene cut — never carry tracks across cuts
    if (cameraAffine?.isSceneCut === true) {
      this.archiveAllActiveTracks();
      this.currentSceneId++;
    } else {
      // 2. Predict all tracks by real VFR dt, then warp by CMC affine before association
      for (let i = 0; i < this.tracks.length; i++) {
        const track = this.tracks[i];
        if (!track) continue;
        track.kf.predict(dt, track.state === 'lost');
        if (cameraAffine && !cameraAffine.isSceneCut) {
          track.kf.applyCameraAffine(cameraAffine.matrix);
        }
      }
    }

    // 3. Split detections into Stage 1 (high_conf) and Stage 2 (low_conf + body_prior)
    const highDets: Detection[] = [];
    const lowDets: Detection[] = [];
    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      if (!det || det.x2 <= det.x1 || det.y2 <= det.y1) continue;
      if (det.source !== 'body_prior' && det.conf >= this.highConfThresh) {
        highDets.push(det);
      } else if (det.conf >= this.lowConfThresh) {
        lowDets.push(det);
      }
    }

    const frameUpdates: FrameTrackUpdate[] = [];
    const matchedTrackIndices = new Set<number>();

    // 4. Stage 1 Association: all active + lost tracks vs high_conf detections
    const stage1Result = this.associate(this.tracks, highDets, this.stage1MaxCost);
    const unmatchedHighDetIndices = new Set<number>(stage1Result.unmatchedCols);

    for (let i = 0; i < stage1Result.matches.length; i++) {
      const pair = stage1Result.matches[i];
      if (!pair) continue;
      const [trackIdx, detIdx] = pair;
      const track = this.tracks[trackIdx];
      const det = highDets[detIdx];
      if (!track || !det) continue;

      matchedTrackIndices.add(trackIdx);
      const obs = this.updateMatchedTrack(track, frameIndex, ptsUs, det);
      frameUpdates.push({ ...obs, trackId: track.id, sceneId: track.sceneId });
    }

    // 5. Stage 2 Association: remaining unmatched ACTIVE tracks vs low_conf + body_prior detections
    const stage2TrackPool: InternalTrack[] = [];
    const stage2OriginalIndices: number[] = [];
    for (let i = 0; i < stage1Result.unmatchedRows.length; i++) {
      const idx = stage1Result.unmatchedRows[i];
      if (idx === undefined) continue;
      const track = this.tracks[idx];
      if (track && track.state === 'active') {
        stage2TrackPool.push(track);
        stage2OriginalIndices.push(idx);
      }
    }

    const stage2Result = this.associate(stage2TrackPool, lowDets, this.stage2MaxCost);
    const unmatchedLowDetIndices = new Set<number>(stage2Result.unmatchedCols);

    for (let i = 0; i < stage2Result.matches.length; i++) {
      const pair = stage2Result.matches[i];
      if (!pair) continue;
      const [poolIdx, detIdx] = pair;
      const trackIdx = stage2OriginalIndices[poolIdx];
      if (trackIdx === undefined) continue;
      const track = this.tracks[trackIdx];
      const det = lowDets[detIdx];
      if (!track || !det) continue;

      matchedTrackIndices.add(trackIdx);
      const obs = this.updateMatchedTrack(track, frameIndex, ptsUs, det);
      frameUpdates.push({ ...obs, trackId: track.id, sceneId: track.sceneId });
    }

    // 6. Unmatched tracks enter/continue coasting up to MAX_LOST_SEC
    const survivingTracks: InternalTrack[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      const track = this.tracks[i];
      if (!track) continue;

      if (matchedTrackIndices.has(i)) {
        survivingTracks.push(track);
      } else {
        track.state = 'lost';
        track.lostSec += dt;
        if (track.lostSec > this.maxLostSec) {
          this.archiveTrack(track);
        } else {
          survivingTracks.push(track);
        }
      }
    }
    this.tracks = survivingTracks;

    // 7. Spawn new tracks for unmatched high_conf detections
    for (const detIdx of unmatchedHighDetIndices) {
      const det = highDets[detIdx];
      if (!det) continue;
      const obs = this.spawnTrack(frameIndex, ptsUs, det);
      frameUpdates.push(obs);
    }

    // 8. Rescue completely isolated body_prior detections that do not overlap any active track
    for (const detIdx of unmatchedLowDetIndices) {
      const det = lowDets[detIdx];
      if (!det || det.source !== 'body_prior') continue;
      let overlapsExisting = false;
      for (let t = 0; t < this.tracks.length; t++) {
        const track = this.tracks[t];
        if (!track) continue;
        if (computeBoxIoU(det, track.kf.getNormalizedBox()) >= 0.2) {
          overlapsExisting = true;
          break;
        }
      }
      if (!overlapsExisting) {
        const obs = this.spawnTrack(frameIndex, ptsUs, det);
        frameUpdates.push(obs);
      }
    }

    return frameUpdates;
  }

  /** Flushes all active/lost tracks into finalized Tracklet[] sorted by sceneId & trackId. */
  public finalize(): Tracklet[] {
    this.archiveAllActiveTracks();
    const all = [...this.completedTracklets];
    all.sort((a, b) => (a.sceneId !== b.sceneId ? a.sceneId - b.sceneId : a.id - b.id));
    return all;
  }

  private associate(
    tracks: readonly InternalTrack[],
    dets: readonly Detection[],
    maxCost: number,
  ): LinearAssignmentResult {
    if (tracks.length === 0 || dets.length === 0) {
      const unmatchedRows: number[] = [];
      for (let r = 0; r < tracks.length; r++) unmatchedRows.push(r);
      const unmatchedCols: number[] = [];
      for (let c = 0; c < dets.length; c++) unmatchedCols.push(c);
      return { matches: [], unmatchedRows, unmatchedCols };
    }

    const costMatrix: Float64Array[] = new Array<Float64Array>(tracks.length);
    for (let r = 0; r < tracks.length; r++) {
      const track = tracks[r];
      const row = new Float64Array(dets.length);
      const tBox = track ? track.kf.getNormalizedBox() : { x1: 0, y1: 0, x2: 0, y2: 0 };
      for (let c = 0; c < dets.length; c++) {
        const det = dets[c];
        row[c] = det ? computeSmallHeadAssociationCost(tBox, det) : Number.POSITIVE_INFINITY;
      }
      costMatrix[r] = row;
    }

    return linearAssignment(costMatrix, maxCost);
  }

  private updateMatchedTrack(
    track: InternalTrack,
    frameIndex: number,
    ptsUs: number,
    det: Detection,
  ): TrackObservation {
    const meas = normalizedBoxToCenterSize(det);
    track.kf.update(meas, det.conf);
    track.state = 'active';
    track.lostSec = 0;
    track.avgColorHist = updateEmaHistogram(track.avgColorHist, det.colorHist);

    const vel = track.kf.getVelocity();
    const obsSource: TrackObservation['source'] =
      det.source === 'body_prior'
        ? 'body_prior'
        : det.source === 'manual'
          ? 'manual'
          : 'detected';

    // Store raw observed box coordinates so downstream One-Euro envelope clamp
    // guarantees strict containment of the actual detection!
    const obs: TrackObservation = {
      frameIndex,
      ptsUs,
      cx: meas.cx,
      cy: meas.cy,
      w: meas.w,
      h: meas.h,
      vx: vel.vx,
      vy: vel.vy,
      conf: det.conf,
      source: obsSource,
    };
    track.observations.push(obs);
    return obs;
  }

  private spawnTrack(
    frameIndex: number,
    ptsUs: number,
    det: Detection,
  ): FrameTrackUpdate {
    const meas = normalizedBoxToCenterSize(det);
    const id = this.nextTrackId++;
    const obsSource: TrackObservation['source'] =
      det.source === 'body_prior'
        ? 'body_prior'
        : det.source === 'manual'
          ? 'manual'
          : 'detected';

    const obs: TrackObservation = {
      frameIndex,
      ptsUs,
      cx: meas.cx,
      cy: meas.cy,
      w: meas.w,
      h: meas.h,
      vx: 0,
      vy: 0,
      conf: det.conf,
      source: obsSource,
    };

    const track: InternalTrack = {
      id,
      sceneId: this.currentSceneId,
      kf: new VfrNsaKalmanFilter(meas),
      state: 'active',
      lostSec: 0,
      observations: [obs],
      avgColorHist: det.colorHist ? new Float32Array(det.colorHist) : undefined,
    };
    this.tracks.push(track);
    return { ...obs, trackId: id, sceneId: track.sceneId };
  }

  private archiveTrack(track: InternalTrack): void {
    if (track.observations.length === 0) return;
    const tracklet: Tracklet = {
      id: track.id,
      sceneId: track.sceneId,
      observations: track.observations,
    };
    if (track.avgColorHist) {
      tracklet.avgColorHist = track.avgColorHist;
    }
    this.completedTracklets.push(tracklet);
  }

  private archiveAllActiveTracks(): void {
    for (let i = 0; i < this.tracks.length; i++) {
      const t = this.tracks[i];
      if (t) this.archiveTrack(t);
    }
    this.tracks = [];
  }
}
