import { TRACKING_CONFIG } from '../config/constants.ts';
import type { CameraAffine, NormalizedBox } from '../types/domain.ts';

export const CMC_LUMA_WIDTH = 160;
export const CMC_LUMA_HEIGHT = 90;

const MAX_CORNERS = 80;
const RANSAC_ITERATIONS = 30;
const LK_WINDOW_RADIUS = 3;
const LK_MAX_ITERS = 8;
const CORNER_BORDER = 6;
const CORNER_NMS_RADIUS = 5;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Downsamples an RGBA frame to a 160x90 8-bit grayscale luma buffer using
 * box-area averaging (when shrinking) or bilinear sampling (when enlarging).
 */
export function downsampleToLuma160x90(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8Array {
  const dstW = CMC_LUMA_WIDTH;
  const dstH = CMC_LUMA_HEIGHT;
  const out = new Uint8Array(dstW * dstH);
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return out;
  }

  const scaleX = width / dstW;
  const scaleY = height / dstH;

  if (scaleX >= 1 && scaleY >= 1) {
    // Area average with bounded inner samples (up to 4x4 taps per destination pixel for speed)
    for (let dy = 0; dy < dstH; dy++) {
      const sy0 = dy * scaleY;
      const sy1 = Math.min(height, sy0 + scaleY);
      const ySteps = Math.max(1, Math.min(4, Math.ceil(sy1 - sy0)));
      const yStep = (sy1 - sy0) / ySteps;
      const dstRow = dy * dstW;

      for (let dx = 0; dx < dstW; dx++) {
        const sx0 = dx * scaleX;
        const sx1 = Math.min(width, sx0 + scaleX);
        const xSteps = Math.max(1, Math.min(4, Math.ceil(sx1 - sx0)));
        const xStep = (sx1 - sx0) / xSteps;

        let sum = 0;
        let count = 0;
        for (let iy = 0; iy < ySteps; iy++) {
          const py = Math.min(height - 1, Math.floor(sy0 + (iy + 0.5) * yStep));
          const rowOff = py * width * 4;
          for (let ix = 0; ix < xSteps; ix++) {
            const px = Math.min(width - 1, Math.floor(sx0 + (ix + 0.5) * xStep));
            const idx = rowOff + px * 4;
            const r = rgba[idx] ?? 0;
            const g = rgba[idx + 1] ?? 0;
            const b = rgba[idx + 2] ?? 0;
            // BT.601 integer approximation: 0.299R + 0.587G + 0.114B
            sum += (77 * r + 150 * g + 29 * b) >> 8;
            count++;
          }
        }
        out[dstRow + dx] = count > 0 ? Math.round(sum / count) : 0;
      }
    }
  } else {
    // Bilinear sampling for small inputs
    for (let dy = 0; dy < dstH; dy++) {
      const sy = ((dy + 0.5) * height) / dstH - 0.5;
      const y0 = clamp(Math.floor(sy), 0, height - 1);
      const y1 = Math.min(height - 1, y0 + 1);
      const fy = clamp(sy - y0, 0, 1);
      const dstRow = dy * dstW;

      for (let dx = 0; dx < dstW; dx++) {
        const sx = ((dx + 0.5) * width) / dstW - 0.5;
        const x0 = clamp(Math.floor(sx), 0, width - 1);
        const x1 = Math.min(width - 1, x0 + 1);
        const fx = clamp(sx - x0, 0, 1);

        const l00 = lumaAtRgba(rgba, (y0 * width + x0) * 4);
        const l10 = lumaAtRgba(rgba, (y0 * width + x1) * 4);
        const l01 = lumaAtRgba(rgba, (y1 * width + x0) * 4);
        const l11 = lumaAtRgba(rgba, (y1 * width + x1) * 4);

        const top = l00 + (l10 - l00) * fx;
        const bot = l01 + (l11 - l01) * fx;
        out[dstRow + dx] = Math.round(top + (bot - top) * fy);
      }
    }
  }

  return out;
}

function lumaAtRgba(rgba: Uint8ClampedArray, idx: number): number {
  const r = rgba[idx] ?? 0;
  const g = rgba[idx + 1] ?? 0;
  const b = rgba[idx + 2] ?? 0;
  return (77 * r + 150 * g + 29 * b) >> 8;
}

/**
 * Computes a 16-bin L1-normalized HSV color histogram over the full frame or
 * a normalized ROI box:
 * - Bins 0..11: 12 chromatic hue bins (30 deg each) weighted by saturation
 * - Bins 12..15: 4 achromatic value bins for low-saturation/dark pixels
 */
export function computeColorHistogram16(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  box?: NormalizedBox,
): Float32Array {
  const hist = new Float32Array(16);
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return hist;
  }

  const x1 = box ? clamp(Math.floor(box.x1 * width), 0, width - 1) : 0;
  const y1 = box ? clamp(Math.floor(box.y1 * height), 0, height - 1) : 0;
  const x2 = box ? clamp(Math.ceil(box.x2 * width), x1 + 1, width) : width;
  const y2 = box ? clamp(Math.ceil(box.y2 * height), y1 + 1, height) : height;

  const roiW = Math.max(1, x2 - x1);
  const roiH = Math.max(1, y2 - y1);
  // Target at most ~4096 pixel samples per ROI for predictable sub-ms cost
  const totalPixels = roiW * roiH;
  const stride = totalPixels > 4096 ? Math.max(1, Math.floor(Math.sqrt(totalPixels / 4096))) : 1;

  let weightSum = 0;
  for (let y = y1; y < y2; y += stride) {
    const rowOff = y * width * 4;
    for (let x = x1; x < x2; x += stride) {
      const idx = rowOff + x * 4;
      const r = (rgba[idx] ?? 0) / 255;
      const g = (rgba[idx + 1] ?? 0) / 255;
      const b = (rgba[idx + 2] ?? 0) / 255;

      const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
      const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
      const delta = maxC - minC;
      const sat = maxC > 1e-6 ? delta / maxC : 0;
      const val = maxC;

      if (sat >= 0.16 && val >= 0.12 && delta > 1e-6) {
        let hue6: number;
        if (maxC === r) {
          hue6 = ((g - b) / delta) % 6;
          if (hue6 < 0) hue6 += 6;
        } else if (maxC === g) {
          hue6 = (b - r) / delta + 2;
        } else {
          hue6 = (r - g) / delta + 4;
        }
        const bin = Math.min(11, Math.floor(hue6 * 2));
        const w = 0.5 + 0.5 * sat;
        hist[bin] = (hist[bin] ?? 0) + w;
        weightSum += w;
      } else {
        const vBin = 12 + Math.min(3, Math.floor(val * 4));
        hist[vBin] = (hist[vBin] ?? 0) + 1;
        weightSum += 1;
      }
    }
  }

  if (weightSum > 0) {
    const inv = 1 / weightSum;
    for (let i = 0; i < 16; i++) {
      hist[i] = (hist[i] ?? 0) * inv;
    }
  }
  return hist;
}

/**
 * Bhattacharyya distance in [0, 1] between two normalized histograms.
 * Returns 0 for identical distributions and 1 for disjoint distributions.
 */
export function bhattacharyyaDistance(h1: Float32Array, h2: Float32Array): number {
  const n = Math.min(h1.length, h2.length);
  if (n === 0) return 0;

  let sum1 = 0;
  let sum2 = 0;
  for (let i = 0; i < n; i++) {
    sum1 += Math.max(0, h1[i] ?? 0);
    sum2 += Math.max(0, h2[i] ?? 0);
  }
  if (sum1 <= 1e-12 && sum2 <= 1e-12) return 0;
  if (sum1 <= 1e-12 || sum2 <= 1e-12) return 1;

  let bc = 0;
  const invNorm = 1 / Math.sqrt(sum1 * sum2);
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, h1[i] ?? 0);
    const b = Math.max(0, h2[i] ?? 0);
    bc += Math.sqrt(a * b) * invNorm;
  }
  return Math.sqrt(Math.max(0, 1 - Math.min(1, bc)));
}

/**
 * Cosine similarity in [0, 1] between two non-negative histograms.
 */
export function histogramCosineSimilarity(h1: Float32Array, h2: Float32Array): number {
  const n = Math.min(h1.length, h2.length);
  let dot = 0;
  let n1 = 0;
  let n2 = 0;
  for (let i = 0; i < n; i++) {
    const a = h1[i] ?? 0;
    const b = h2[i] ?? 0;
    dot += a * b;
    n1 += a * a;
    n2 += b * b;
  }
  const denom = Math.sqrt(n1 * n2);
  if (denom <= 1e-12) return 0;
  return clamp(dot / denom, 0, 1);
}

function createIdentityAffine(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 1, 0]);
}

function isInsideExcludeBox(
  nx: number,
  ny: number,
  excludeBoxes: readonly NormalizedBox[] | undefined,
): boolean {
  if (!excludeBoxes || excludeBoxes.length === 0) return false;
  for (let i = 0; i < excludeBoxes.length; i++) {
    const b = excludeBoxes[i];
    if (b && nx >= b.x1 && nx <= b.x2 && ny >= b.y1 && ny <= b.y2) {
      return true;
    }
  }
  return false;
}

interface CornerPoint {
  x: number;
  y: number;
  score: number;
}

/**
 * Extracts up to MAX_CORNERS Shi-Tomasi corners (min eigenvalue of 3x3 structure tensor)
 * outside `excludeBoxes`, with spatial non-maximum suppression.
 */
function detectShiTomasiCorners(
  luma: Uint8Array,
  w: number,
  h: number,
  excludeBoxes?: readonly NormalizedBox[],
): CornerPoint[] {
  const border = Math.min(CORNER_BORDER, Math.floor(Math.min(w, h) / 6));
  if (w < border * 2 + 4 || h < border * 2 + 4) return [];

  const n = w * h;
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);

  // Sobel gradients
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    const prevRow = (y - 1) * w;
    const nextRow = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const tl = luma[prevRow + x - 1] ?? 0;
      const tc = luma[prevRow + x] ?? 0;
      const tr = luma[prevRow + x + 1] ?? 0;
      const ml = luma[row + x - 1] ?? 0;
      const mr = luma[row + x + 1] ?? 0;
      const bl = luma[nextRow + x - 1] ?? 0;
      const bc = luma[nextRow + x] ?? 0;
      const br = luma[nextRow + x + 1] ?? 0;

      gx[row + x] = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * 0.125;
      gy[row + x] = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * 0.125;
    }
  }

  const response = new Float32Array(n);
  let maxResp = 0;

  // 3x3 window structure tensor min-eigenvalue
  for (let y = border; y < h - border; y++) {
    const ny = (y + 0.5) / h;
    for (let x = border; x < w - border; x++) {
      const nx = (x + 0.5) / w;
      if (isInsideExcludeBox(nx, ny, excludeBoxes)) continue;

      let sxx = 0;
      let syy = 0;
      let sxy = 0;
      for (let wy = -1; wy <= 1; wy++) {
        const wRow = (y + wy) * w;
        for (let wx = -1; wx <= 1; wx++) {
          const ix = gx[wRow + x + wx] ?? 0;
          const iy = gy[wRow + x + wx] ?? 0;
          sxx += ix * ix;
          syy += iy * iy;
          sxy += ix * iy;
        }
      }
      const trace = sxx + syy;
      const diff = sxx - syy;
      const disc = Math.sqrt(diff * diff + 4 * sxy * sxy);
      const minEig = 0.5 * (trace - disc);
      if (minEig > 12) {
        response[y * w + x] = minEig;
        if (minEig > maxResp) maxResp = minEig;
      }
    }
  }

  if (maxResp <= 12) return [];
  const threshold = Math.max(12, maxResp * 0.015);

  const candidates: CornerPoint[] = [];
  for (let y = border; y < h - border; y++) {
    const row = y * w;
    for (let x = border; x < w - border; x++) {
      const val = response[row + x] ?? 0;
      if (val < threshold) continue;
      // 3x3 local maximum check
      let isMax = true;
      for (let wy = -1; wy <= 1 && isMax; wy++) {
        const wRow = (y + wy) * w;
        for (let wx = -1; wx <= 1; wx++) {
          if (wx === 0 && wy === 0) continue;
          if ((response[wRow + x + wx] ?? 0) > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        candidates.push({ x, y, score: val });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);

  // Spatial NMS so corners span the full background
  const selected: CornerPoint[] = [];
  const minDistSq = CORNER_NMS_RADIUS * CORNER_NMS_RADIUS;
  for (let i = 0; i < candidates.length && selected.length < MAX_CORNERS; i++) {
    const c = candidates[i];
    if (!c) continue;
    let tooClose = false;
    for (let j = 0; j < selected.length; j++) {
      const s = selected[j];
      if (!s) continue;
      const dx = c.x - s.x;
      const dy = c.y - s.y;
      if (dx * dx + dy * dy < minDistSq) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose) {
      selected.push(c);
    }
  }
  return selected;
}

/** Downsamples a luma buffer by 2x with 2x2 box averaging for pyramid level 1. */
function downsampleHalf(luma: Uint8Array, w: number, h: number): { data: Uint8Array; w: number; h: number } {
  const hw = Math.max(1, w >> 1);
  const hh = Math.max(1, h >> 1);
  const out = new Uint8Array(hw * hh);
  for (let y = 0; y < hh; y++) {
    const sy0 = y * 2;
    const sy1 = Math.min(h - 1, sy0 + 1);
    const r0 = sy0 * w;
    const r1 = sy1 * w;
    const dstRow = y * hw;
    for (let x = 0; x < hw; x++) {
      const sx0 = x * 2;
      const sx1 = Math.min(w - 1, sx0 + 1);
      const sum =
        (luma[r0 + sx0] ?? 0) +
        (luma[r0 + sx1] ?? 0) +
        (luma[r1 + sx0] ?? 0) +
        (luma[r1 + sx1] ?? 0);
      out[dstRow + x] = (sum + 2) >> 2;
    }
  }
  return { data: out, w: hw, h: hh };
}

function sampleBilinear(img: Uint8Array, w: number, h: number, x: number, y: number): number {
  const cx = clamp(x, 0, w - 1.0001);
  const cy = clamp(y, 0, h - 1.0001);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const p00 = img[y0 * w + x0] ?? 0;
  const p10 = img[y0 * w + x1] ?? 0;
  const p01 = img[y1 * w + x0] ?? 0;
  const p11 = img[y1 * w + x1] ?? 0;

  const top = p00 + (p10 - p00) * fx;
  const bot = p01 + (p11 - p01) * fx;
  return top + (bot - top) * fy;
}

/**
 * Single-level inverse-compositional / Gauss-Newton Lucas-Kanade refinement for one point.
 */
function lkRefinePoint(
  prev: Uint8Array,
  curr: Uint8Array,
  w: number,
  h: number,
  px: number,
  py: number,
  initDx: number,
  initDy: number,
): { dx: number; dy: number; ok: boolean; err: number } {
  const r = LK_WINDOW_RADIUS;
  if (px < r + 1 || px >= w - r - 1 || py < r + 1 || py >= h - r - 1) {
    return { dx: initDx, dy: initDy, ok: false, err: 255 };
  }

  // Precompute template patch gradients in prev
  const patchSize = (2 * r + 1) * (2 * r + 1);
  const tpl = new Float32Array(patchSize);
  const ixArr = new Float32Array(patchSize);
  const iyArr = new Float32Array(patchSize);

  let gxx = 0;
  let gyy = 0;
  let gxy = 0;
  let idx = 0;

  for (let wy = -r; wy <= r; wy++) {
    const sy = py + wy;
    for (let wx = -r; wx <= r; wx++) {
      const sx = px + wx;
      const val = sampleBilinear(prev, w, h, sx, sy);
      const ix = 0.5 * (sampleBilinear(prev, w, h, sx + 1, sy) - sampleBilinear(prev, w, h, sx - 1, sy));
      const iy = 0.5 * (sampleBilinear(prev, w, h, sx, sy + 1) - sampleBilinear(prev, w, h, sx, sy - 1));
      tpl[idx] = val;
      ixArr[idx] = ix;
      iyArr[idx] = iy;
      gxx += ix * ix;
      gyy += iy * iy;
      gxy += ix * iy;
      idx++;
    }
  }

  const det = gxx * gyy - gxy * gxy;
  if (det < 1e-2) {
    return { dx: initDx, dy: initDy, ok: false, err: 255 };
  }
  const invDet = 1 / det;

  let dx = initDx;
  let dy = initDy;

  for (let iter = 0; iter < LK_MAX_ITERS; iter++) {
    const cx = px + dx;
    const cy = py + dy;
    if (cx < r || cx >= w - r || cy < r || cy >= h - r) {
      return { dx, dy, ok: false, err: 255 };
    }

    let bx = 0;
    let by = 0;
    let k = 0;
    for (let wy = -r; wy <= r; wy++) {
      const ty = cy + wy;
      for (let wx = -r; wx <= r; wx++) {
        const tx = cx + wx;
        const diff = (tpl[k] ?? 0) - sampleBilinear(curr, w, h, tx, ty);
        bx += diff * (ixArr[k] ?? 0);
        by += diff * (iyArr[k] ?? 0);
        k++;
      }
    }

    const stepX = (gyy * bx - gxy * by) * invDet;
    const stepY = (-gxy * bx + gxx * by) * invDet;
    dx += stepX;
    dy += stepY;

    if (stepX * stepX + stepY * stepY < 1e-4) {
      break;
    }
  }

  // Compute mean absolute photometric residual
  const finalCx = px + dx;
  const finalCy = py + dy;
  if (finalCx < r || finalCx >= w - r || finalCy < r || finalCy >= h - r) {
    return { dx, dy, ok: false, err: 255 };
  }

  let absErr = 0;
  let k = 0;
  for (let wy = -r; wy <= r; wy++) {
    for (let wx = -r; wx <= r; wx++) {
      absErr += Math.abs((tpl[k] ?? 0) - sampleBilinear(curr, w, h, finalCx + wx, finalCy + wy));
      k++;
    }
  }
  const mae = absErr / patchSize;
  return { dx, dy, ok: mae < 38, err: mae };
}

interface PointCorrespondence {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Solves exact 2x3 affine from 3 point correspondences. Returns null if collinear/degenerate. */
function solveAffine3Points(
  p0: PointCorrespondence,
  p1: PointCorrespondence,
  p2: PointCorrespondence,
): Float32Array | null {
  const x0 = p0.x0;
  const y0 = p0.y0;
  const x1 = p1.x0;
  const y1 = p1.y0;
  const x2 = p2.x0;
  const y2 = p2.y0;

  const det = x0 * (y1 - y2) - y0 * (x1 - x2) + (x1 * y2 - x2 * y1);
  if (Math.abs(det) < 1e-6) return null;
  const invDet = 1 / det;

  // Inverse of [[x0, y0, 1], [x1, y1, 1], [x2, y2, 1]]
  const m00 = (y1 - y2) * invDet;
  const m01 = (y2 - y0) * invDet;
  const m02 = (y0 - y1) * invDet;

  const m10 = (x2 - x1) * invDet;
  const m11 = (x0 - x2) * invDet;
  const m12 = (x1 - x0) * invDet;

  const m20 = (x1 * y2 - x2 * y1) * invDet;
  const m21 = (x2 * y0 - x0 * y2) * invDet;
  const m22 = (x0 * y1 - x1 * y0) * invDet;

  const a = m00 * p0.x1 + m01 * p1.x1 + m02 * p2.x1;
  const b = m10 * p0.x1 + m11 * p1.x1 + m12 * p2.x1;
  const tx = m20 * p0.x1 + m21 * p1.x1 + m22 * p2.x1;

  const c = m00 * p0.y1 + m01 * p1.y1 + m02 * p2.y1;
  const d = m10 * p0.y1 + m11 * p1.y1 + m12 * p2.y1;
  const ty = m20 * p0.y1 + m21 * p1.y1 + m22 * p2.y1;

  const linearDet = a * d - b * c;
  if (!Number.isFinite(linearDet) || linearDet < 0.5 || linearDet > 2.0) {
    return null;
  }

  return new Float32Array([a, b, tx, c, d, ty]);
}

/** Ordinary least-squares fit of 2x3 affine over an inlier set. */
function fitAffineLeastSquares(points: readonly PointCorrespondence[]): Float32Array | null {
  if (points.length < 3) return null;

  // Normal equations M = A^T A (symmetric 3x3)
  let sxx = 0;
  let sxy = 0;
  let sx = 0;
  let syy = 0;
  let sy = 0;
  const n = points.length;

  let rx0 = 0;
  let rx1 = 0;
  let rx2 = 0;
  let ry0 = 0;
  let ry1 = 0;
  let ry2 = 0;

  for (let i = 0; i < n; i++) {
    const p = points[i];
    if (!p) continue;
    sxx += p.x0 * p.x0;
    sxy += p.x0 * p.y0;
    sx += p.x0;
    syy += p.y0 * p.y0;
    sy += p.y0;

    rx0 += p.x0 * p.x1;
    rx1 += p.y0 * p.x1;
    rx2 += p.x1;

    ry0 += p.x0 * p.y1;
    ry1 += p.y0 * p.y1;
    ry2 += p.y1;
  }

  // Invert 3x3 symmetric matrix [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]]
  const c00 = syy * n - sy * sy;
  const c01 = -(sxy * n - sy * sx);
  const c02 = sxy * sy - syy * sx;

  const c11 = sxx * n - sx * sx;
  const c12 = -(sxx * sy - sxy * sx);
  const c22 = sxx * syy - sxy * sxy;

  const det = sxx * c00 + sxy * c01 + sx * c02;
  if (Math.abs(det) < 1e-10) return null;
  const invDet = 1 / det;

  const a = (c00 * rx0 + c01 * rx1 + c02 * rx2) * invDet;
  const b = (c01 * rx0 + c11 * rx1 + c12 * rx2) * invDet;
  const tx = (c02 * rx0 + c12 * rx1 + c22 * rx2) * invDet;

  const c = (c00 * ry0 + c01 * ry1 + c02 * ry2) * invDet;
  const d = (c01 * ry0 + c11 * ry1 + c12 * ry2) * invDet;
  const ty = (c02 * ry0 + c12 * ry1 + c22 * ry2) * invDet;

  const linearDet = a * d - b * c;
  if (!Number.isFinite(linearDet) || linearDet < 0.5 || linearDet > 2.0) {
    return null;
  }

  return new Float32Array([a, b, tx, c, d, ty]);
}

/** Deterministic xorshift32 PRNG for reproducible RANSAC sampling. */
function nextRand(state: { s: number }): number {
  let x = state.s | 0;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  state.s = x;
  return (x >>> 0) / 4294967296;
}

/**
 * Estimates camera motion (2x3 affine in normalized [0..1] coordinates) via
 * Shi-Tomasi corners + 2-level pyramidal Lucas-Kanade optical flow + RANSAC,
 * and detects hard scene cuts via Bhattacharyya histogram distance + luma MAE
 * + optical flow inlier ratio.
 */
export function estimateCameraMotionAndSceneCut(
  prevLuma: Uint8Array,
  currLuma: Uint8Array,
  prevHist: Float32Array,
  currHist: Float32Array,
  w: number,
  h: number,
  excludeBoxes?: NormalizedBox[],
): CameraAffine {
  const pixelCount = Math.min(prevLuma.length, currLuma.length, w * h);
  if (w <= 0 || h <= 0 || pixelCount === 0) {
    return { matrix: createIdentityAffine(), inlierRatio: 1, isSceneCut: false };
  }

  // 1. Luma MAE + Color histogram Bhattacharyya distance
  let absDiffSum = 0;
  for (let i = 0; i < pixelCount; i++) {
    absDiffSum += Math.abs((prevLuma[i] ?? 0) - (currLuma[i] ?? 0));
  }
  const lumaMae = absDiffSum / (pixelCount * 255);
  const histDist = bhattacharyyaDistance(prevHist, currHist);

  // Extreme scene cut fast-path
  if (
    (histDist >= TRACKING_CONFIG.SCENE_CUT_HIST_DIST && lumaMae >= TRACKING_CONFIG.SCENE_CUT_LUMA_MAE) ||
    histDist >= TRACKING_CONFIG.SCENE_CUT_HIST_DIST * 1.45
  ) {
    return { matrix: createIdentityAffine(), inlierRatio: 0, isSceneCut: true };
  }

  // 2. Detect up to 80 Shi-Tomasi corners outside foreground excludeBoxes
  const corners = detectShiTomasiCorners(prevLuma, w, h, excludeBoxes);
  if (corners.length < 4) {
    const isCut =
      histDist >= TRACKING_CONFIG.SCENE_CUT_HIST_DIST ||
      lumaMae >= TRACKING_CONFIG.SCENE_CUT_LUMA_MAE * 1.5;
    return {
      matrix: createIdentityAffine(),
      inlierRatio: isCut ? 0 : 1,
      isSceneCut: isCut,
    };
  }

  // 3. Build 2-level Gaussian/box pyramid and track with coarse-to-fine Lucas-Kanade
  const prevL1 = downsampleHalf(prevLuma, w, h);
  const currL1 = downsampleHalf(currLuma, w, h);

  const tracked: PointCorrespondence[] = [];
  const invW = 1 / w;
  const invH = 1 / h;

  for (let i = 0; i < corners.length; i++) {
    const c = corners[i];
    if (!c) continue;

    // Coarse level 1 tracking
    const coarse = lkRefinePoint(
      prevL1.data,
      currL1.data,
      prevL1.w,
      prevL1.h,
      c.x * 0.5,
      c.y * 0.5,
      0,
      0,
    );

    // Fine level 0 tracking seeded by 2x coarse displacement (fallback to 0 if coarse failed)
    const initDx = coarse.ok ? coarse.dx * 2 : 0;
    const initDy = coarse.ok ? coarse.dy * 2 : 0;
    const fine = lkRefinePoint(prevLuma, currLuma, w, h, c.x, c.y, initDx, initDy);

    if (fine.ok) {
      tracked.push({
        x0: (c.x + 0.5) * invW,
        y0: (c.y + 0.5) * invH,
        x1: (c.x + fine.dx + 0.5) * invW,
        y1: (c.y + fine.dy + 0.5) * invH,
      });
    }
  }

  // 4. RANSAC 2x3 affine estimation (30 iterations)
  const inlierEps = Math.max(2.0 * invW, 0.012);
  const inlierEpsSq = inlierEps * inlierEps;

  let bestInliers: PointCorrespondence[] = [];
  let bestMatrix: Float32Array | null = null;

  if (tracked.length >= 3) {
    const rng = { s: 0x9e3779b9 ^ (tracked.length * 2654435761) };

    // Also evaluate pure-translation median hypothesis as iteration 0 seed
    const dxs = tracked.map((p) => p.x1 - p.x0).sort((a, b) => a - b);
    const dys = tracked.map((p) => p.y1 - p.y0).sort((a, b) => a - b);
    const midIdx = dxs.length >> 1;
    const medTx = dxs[midIdx] ?? 0;
    const medTy = dys[midIdx] ?? 0;
    const seedAffine = new Float32Array([1, 0, medTx, 0, 1, medTy]);

    const evaluateCandidate = (mat: Float32Array): void => {
      const a = mat[0] ?? 1;
      const b = mat[1] ?? 0;
      const tx = mat[2] ?? 0;
      const c = mat[3] ?? 0;
      const d = mat[4] ?? 1;
      const ty = mat[5] ?? 0;

      const inliers: PointCorrespondence[] = [];
      for (let k = 0; k < tracked.length; k++) {
        const pt = tracked[k];
        if (!pt) continue;
        const px = a * pt.x0 + b * pt.y0 + tx;
        const py = c * pt.x0 + d * pt.y0 + ty;
        const ex = px - pt.x1;
        const ey = py - pt.y1;
        if (ex * ex + ey * ey <= inlierEpsSq) {
          inliers.push(pt);
        }
      }
      if (inliers.length > bestInliers.length) {
        bestInliers = inliers;
        bestMatrix = mat;
      }
    };

    evaluateCandidate(seedAffine);

    const nTracked = tracked.length;
    for (let iter = 0; iter < RANSAC_ITERATIONS; iter++) {
      const i0 = Math.floor(nextRand(rng) * nTracked);
      const i1 = Math.floor(nextRand(rng) * nTracked);
      const i2 = Math.floor(nextRand(rng) * nTracked);
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;

      const p0 = tracked[i0];
      const p1 = tracked[i1];
      const p2 = tracked[i2];
      if (!p0 || !p1 || !p2) continue;

      const candidate = solveAffine3Points(p0, p1, p2);
      if (!candidate) continue;
      evaluateCandidate(candidate);
    }

    // Refit least squares on all inliers
    if (bestInliers.length >= 4) {
      const refined = fitAffineLeastSquares(bestInliers);
      if (refined) {
        bestMatrix = refined;
      }
    }
  }

  const inlierRatio = bestInliers.length / Math.max(1, corners.length);

  // 5. Hard scene cut verdict combining histogram distance, luma MAE, and optical flow inliers
  const lowInliers = inlierRatio < TRACKING_CONFIG.SCENE_CUT_MIN_INLIER_RATIO;
  const isSceneCut =
    (histDist >= TRACKING_CONFIG.SCENE_CUT_HIST_DIST &&
      (lumaMae >= TRACKING_CONFIG.SCENE_CUT_LUMA_MAE * 0.6 || lowInliers)) ||
    (lumaMae >= TRACKING_CONFIG.SCENE_CUT_LUMA_MAE && lowInliers) ||
    (corners.length >= 10 &&
      lowInliers &&
      (histDist >= TRACKING_CONFIG.SCENE_CUT_HIST_DIST * 0.65 ||
        lumaMae >= TRACKING_CONFIG.SCENE_CUT_LUMA_MAE * 0.8));

  if (isSceneCut || !bestMatrix || bestInliers.length < 4) {
    return {
      matrix: createIdentityAffine(),
      inlierRatio,
      isSceneCut,
    };
  }

  return {
    matrix: bestMatrix,
    inlierRatio,
    isSceneCut: false,
  };
}

/**
 * Warps a center-size normalized box `{ cx, cy, w, h }` by a 2x3 affine matrix
 * `[a, b, tx, c, d, ty]`.
 */
export function warpBoxByAffine(
  box: { cx: number; cy: number; w: number; h: number },
  affine: Float32Array,
): { cx: number; cy: number; w: number; h: number } {
  const a = affine[0] ?? 1;
  const b = affine[1] ?? 0;
  const tx = affine[2] ?? 0;
  const c = affine[3] ?? 0;
  const d = affine[4] ?? 1;
  const ty = affine[5] ?? 0;

  const cx = a * box.cx + b * box.cy + tx;
  const cy = c * box.cx + d * box.cy + ty;
  const scaleX = Math.hypot(a, c);
  const scaleY = Math.hypot(b, d);

  const w = clamp(box.w * (Number.isFinite(scaleX) && scaleX > 1e-3 ? scaleX : 1), 1e-4, 2.0);
  const h = clamp(box.h * (Number.isFinite(scaleY) && scaleY > 1e-3 ? scaleY : 1), 1e-4, 2.0);

  return {
    cx: Number.isFinite(cx) ? cx : box.cx,
    cy: Number.isFinite(cy) ? cy : box.cy,
    w,
    h,
  };
}
