import { MOSAIC_DEFAULTS, TRACKING_CONFIG } from '../config/constants.ts';
import type {
  FrameAnalysisRecord,
  ManualOverride,
  MosaicMaskItem,
  MosaicSettings,
  NormalizedBox,
  Tracklet,
  TrackObservation,
  TrackSummary,
  UncertainMoment,
} from '../types/domain.ts';
import { histogramCosineSimilarity } from './cmcOpticalFlow.ts';
import { computeBoxIoU } from './deimv2Detector.ts';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * 1D One-Euro adaptive low-pass filter (Casiez et al., 2012).
 * Minimizes jitter at low speeds while eliminating lag at high sports speeds.
 */
export class OneEuroFilter1D {
  private readonly minCutoff: number;
  private readonly beta: number;
  private readonly dCutoff: number;
  private xPrev: number | null = null;
  private dxPrev = 0;

  constructor(
    minCutoff: number = TRACKING_CONFIG.ONE_EURO_MIN_CUTOFF,
    beta: number = TRACKING_CONFIG.ONE_EURO_BETA,
    dCutoff: number = TRACKING_CONFIG.ONE_EURO_D_CUTOFF,
  ) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  private static alpha(cutoff: number, dtSec: number): number {
    const tau = 1 / (2 * Math.PI * Math.max(cutoff, 1e-4));
    return 1 / (1 + tau / Math.max(dtSec, 1e-4));
  }

  public filter(value: number, dtSec: number): number {
    if (this.xPrev === null) {
      this.xPrev = value;
      this.dxPrev = 0;
      return value;
    }

    const dt = clamp(dtSec, 0.001, 0.25);
    const dx = (value - this.xPrev) / dt;
    const aD = OneEuroFilter1D.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const aX = OneEuroFilter1D.alpha(cutoff, dt);
    const xHat = aX * value + (1 - aX) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }

  public reset(): void {
    this.xPrev = null;
    this.dxPrev = 0;
  }
}

function mergeColorHistograms(
  hA: Float32Array | undefined,
  weightA: number,
  hB: Float32Array | undefined,
  weightB: number,
): Float32Array | undefined {
  if (!hA && !hB) return undefined;
  if (hA && !hB) return new Float32Array(hA);
  if (!hA && hB) return new Float32Array(hB);
  if (!hA || !hB) return undefined;

  const n = Math.min(hA.length, hB.length);
  const out = new Float32Array(n);
  const totalW = Math.max(1e-6, weightA + weightB);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = ((hA[i] ?? 0) * weightA + (hB[i] ?? 0) * weightB) / totalW;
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
 * Forward-backward Tracklet Stitching strictly grouped by `sceneId`.
 * NEVER merges tracklets across different scene IDs (scene cuts).
 */
export function stitchTrackletsByScene(
  tracklets: readonly Tracklet[],
  maxGapSec: number = TRACKING_CONFIG.MAX_STITCH_GAP_SEC,
  minColorCosSim = 0.45,
): Tracklet[] {
  // Group tracklets strictly by sceneId
  const byScene = new Map<number, Tracklet[]>();
  for (let i = 0; i < tracklets.length; i++) {
    const t = tracklets[i];
    if (!t || t.observations.length === 0) continue;
    const sortedObs = [...t.observations].sort((a, b) => a.frameIndex - b.frameIndex);
    const clone: Tracklet = {
      id: t.id,
      sceneId: t.sceneId,
      observations: sortedObs,
    };
    if (t.avgColorHist) {
      clone.avgColorHist = new Float32Array(t.avgColorHist);
    }
    const list = byScene.get(t.sceneId);
    if (list) {
      list.push(clone);
    } else {
      byScene.set(t.sceneId, [clone]);
    }
  }

  const stitchedAll: Tracklet[] = [];

  for (const [, sceneTracks] of byScene) {
    // Iteratively merge the lowest-cost valid pair (A -> B) within this scene
    let merged = true;
    while (merged && sceneTracks.length > 1) {
      merged = false;
      let bestIdxA = -1;
      let bestIdxB = -1;
      let bestCost = Number.POSITIVE_INFINITY;

      for (let i = 0; i < sceneTracks.length; i++) {
        const trackA = sceneTracks[i];
        if (!trackA || trackA.observations.length === 0) continue;
        const lastA = trackA.observations[trackA.observations.length - 1];
        if (!lastA) continue;

        for (let j = 0; j < sceneTracks.length; j++) {
          if (i === j) continue;
          const trackB = sceneTracks[j];
          if (!trackB || trackB.observations.length === 0) continue;
          const firstB = trackB.observations[0];
          if (!firstB) continue;

          // Strictly temporal order: A ends before B starts
          if (firstB.frameIndex <= lastA.frameIndex) continue;
          const gapSec = (firstB.ptsUs - lastA.ptsUs) / 1e6;
          if (gapSec <= 0 || gapSec > maxGapSec) continue;

          // Scale consistency check
          const sizeRatio = Math.max(
            lastA.h / Math.max(firstB.h, 1e-4),
            firstB.h / Math.max(lastA.h, 1e-4),
          );
          if (sizeRatio > 2.2) continue;

          // Bidirectional kinematic prediction check
          const refSize = Math.max(lastA.w, lastA.h, firstB.w, firstB.h, 0.02);
          const fwdX = lastA.cx + lastA.vx * gapSec;
          const fwdY = lastA.cy + lastA.vy * gapSec;
          const bwdX = firstB.cx - firstB.vx * gapSec;
          const bwdY = firstB.cy - firstB.vy * gapSec;

          const errFwd = Math.hypot(fwdX - firstB.cx, fwdY - firstB.cy) / refSize;
          const errBwd = Math.hypot(bwdX - lastA.cx, bwdY - lastA.cy) / refSize;
          const spatialErr = 0.5 * (errFwd + errBwd);
          const maxSpatialErr = 2.5 + 3.0 * gapSec;
          if (spatialErr > maxSpatialErr) continue;

          // Color histogram cosine similarity check when both histograms exist
          let colorPenalty = 0;
          if (trackA.avgColorHist && trackB.avgColorHist) {
            const cosSim = histogramCosineSimilarity(trackA.avgColorHist, trackB.avgColorHist);
            if (cosSim < minColorCosSim) continue;
            colorPenalty = 1 - cosSim;
          }

          const totalCost = 0.65 * spatialErr + 0.35 * colorPenalty + 0.1 * gapSec;
          if (totalCost < bestCost) {
            bestCost = totalCost;
            bestIdxA = i;
            bestIdxB = j;
          }
        }
      }

      if (bestIdxA !== -1 && bestIdxB !== -1) {
        const trackA = sceneTracks[bestIdxA];
        const trackB = sceneTracks[bestIdxB];
        if (trackA && trackB) {
          const combinedHist = mergeColorHistograms(
            trackA.avgColorHist,
            trackA.observations.length,
            trackB.avgColorHist,
            trackB.observations.length,
          );
          trackA.observations = [...trackA.observations, ...trackB.observations];
          if (combinedHist) {
            trackA.avgColorHist = combinedHist;
          }
          sceneTracks.splice(bestIdxB, 1);
          merged = true;
        }
      }
    }

    for (let i = 0; i < sceneTracks.length; i++) {
      const t = sceneTracks[i];
      if (t) stitchedAll.push(t);
    }
  }

  stitchedAll.sort((a, b) => (a.sceneId !== b.sceneId ? a.sceneId - b.sceneId : a.id - b.id));
  return stitchedAll;
}

/**
 * Summarizes a tracklet for confirmation gating and pre-export Track Review UI.
 * Uses detected / body_prior observations (falling back to all observations if none).
 */
export function summarizeTracklet(tracklet: Tracklet): TrackSummary {
  const allSorted = [...tracklet.observations].sort((a, b) => a.frameIndex - b.frameIndex);
  const directObs = allSorted.filter(
    (o) => o.source === 'detected' || o.source === 'body_prior',
  );
  const basis = directObs.length > 0 ? directObs : allSorted;

  if (basis.length === 0) {
    return {
      trackId: tracklet.id,
      startSec: 0,
      endSec: 0,
      hits: 0,
      meanConf: 0,
      peakConf: 0,
      peakTimeSec: 0,
      peakBox: { x1: 0, y1: 0, x2: 0, y2: 0 },
      flags: ['短時間', '信頼度が低い'],
      suspicious: true,
    };
  }

  const hits = basis.length;
  let sumConf = 0;
  let sumW = 0;
  let minConf = Number.POSITIVE_INFINITY;
  let maxConf = -1;
  let peakObs = basis[0]!;
  let allBodyPrior = true;

  for (let i = 0; i < basis.length; i++) {
    const o = basis[i]!;
    sumConf += o.conf;
    sumW += o.w;
    if (o.conf < minConf) minConf = o.conf;
    if (o.conf > maxConf) {
      maxConf = o.conf;
      peakObs = o;
    }
    if (o.source !== 'body_prior') {
      allBodyPrior = false;
    }
  }

  const meanConf = sumConf / hits;
  const meanW = sumW / hits;
  const startSec = (allSorted[0]?.ptsUs ?? basis[0]!.ptsUs) / 1e6;
  const endSec = (allSorted[allSorted.length - 1]?.ptsUs ?? basis[hits - 1]!.ptsUs) / 1e6;
  const peakBox: NormalizedBox = {
    x1: clamp01(peakObs.cx - 0.5 * peakObs.w),
    y1: clamp01(peakObs.cy - 0.5 * peakObs.h),
    x2: clamp01(peakObs.cx + 0.5 * peakObs.w),
    y2: clamp01(peakObs.cy + 0.5 * peakObs.h),
  };

  const flags: string[] = [];
  if (hits < 6) {
    flags.push('短時間');
  }
  if (meanConf < 0.55) {
    flags.push('信頼度が低い');
  }
  if (maxConf - minConf > 0.45 && hits >= 4) {
    flags.push('信頼度が不安定');
  }
  if (meanW > 0.45) {
    flags.push('巨大な枠');
  }
  if (allBodyPrior) {
    flags.push('体の推定のみ');
  }

  return {
    trackId: tracklet.id,
    startSec,
    endSec,
    hits,
    meanConf,
    peakConf: maxConf,
    peakTimeSec: peakObs.ptsUs / 1e6,
    peakBox,
    flags,
    suspicious: flags.length > 0,
  };
}

export interface StitchAndConfirmOptions {
  maxGapSec?: number;
  minTrackHits?: number;
  minTrackMeanConf?: number;
  strongTrackPeakConf?: number;
  manualOverrides?: readonly ManualOverride[];
}

function trackMatchesFollowExclude(
  tracklet: Tracklet,
  followExcludes: readonly ManualOverride[],
): boolean {
  if (followExcludes.length === 0) return false;
  for (let i = 0; i < tracklet.observations.length; i++) {
    const obs = tracklet.observations[i];
    if (!obs) continue;
    const timeSec = obs.ptsUs / 1e6;
    const obsBox: NormalizedBox = {
      x1: clamp01(obs.cx - 0.5 * obs.w),
      y1: clamp01(obs.cy - 0.5 * obs.h),
      x2: clamp01(obs.cx + 0.5 * obs.w),
      y2: clamp01(obs.cy + 0.5 * obs.h),
    };

    for (let k = 0; k < followExcludes.length; k++) {
      const ov = followExcludes[k];
      if (!ov || timeSec < ov.startSec || timeSec > ov.endSec) continue;
      const centerInside =
        obs.cx >= ov.box.x1 &&
        obs.cx <= ov.box.x2 &&
        obs.cy >= ov.box.y1 &&
        obs.cy <= ov.box.y2;
      if (centerInside || computeBoxIoU(obsBox, ov.box) > 0.25) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Stitches tracklets per scene, removes any track matching a `followTrack: true`
 * exclusion anchor across its ENTIRE lifetime, and applies the Track Confirmation Gate
 * (keeping tracks with `peakConf >= strongTrackPeakConf` OR `hits >= minTrackHits && meanConf >= minTrackMeanConf`).
 */
export function stitchAndConfirmTracklets(
  tracklets: readonly Tracklet[],
  options: StitchAndConfirmOptions = {},
): { confirmed: Tracklet[]; dropped: TrackSummary[] } {
  const maxGapSec = options.maxGapSec ?? TRACKING_CONFIG.MAX_STITCH_GAP_SEC;
  const minTrackHits = options.minTrackHits ?? TRACKING_CONFIG.DEFAULT_MIN_TRACK_HITS;
  const minTrackMeanConf = options.minTrackMeanConf ?? TRACKING_CONFIG.DEFAULT_MIN_TRACK_MEAN_CONF;
  const strongTrackPeakConf =
    options.strongTrackPeakConf ?? TRACKING_CONFIG.DEFAULT_STRONG_TRACK_PEAK_CONF;
  const manualOverrides = options.manualOverrides ?? [];

  const stitched = stitchTrackletsByScene(tracklets, maxGapSec);
  const followExcludes = manualOverrides.filter(
    (ov) => ov.action === 'exclude' && ov.followTrack === true,
  );

  const confirmed: Tracklet[] = [];
  const dropped: TrackSummary[] = [];

  for (let i = 0; i < stitched.length; i++) {
    const tracklet = stitched[i];
    if (!tracklet || tracklet.observations.length === 0) continue;

    const summary = summarizeTracklet(tracklet);

    if (trackMatchesFollowExclude(tracklet, followExcludes)) {
      dropped.push(summary);
      continue;
    }

    const passesGate =
      summary.peakConf >= strongTrackPeakConf ||
      (summary.hits >= minTrackHits && summary.meanConf >= minTrackMeanConf);

    if (passesGate) {
      confirmed.push(tracklet);
    } else {
      dropped.push(summary);
    }
  }

  return { confirmed, dropped };
}

/**
 * Fills interior missing frame gaps within a single tracklet using Cubic Hermite
 * spline interpolation and uncertainty box expansion:
 *   expansion = min(MAX_GAP_EXPANSION, 1 + GAP_EXPANSION_PER_FRAME * distFromObserved)
 */
export function interpolateTrackletGaps(
  tracklet: Tracklet,
  frameTimestampsUs?: readonly number[],
): Tracklet {
  const sorted = [...tracklet.observations].sort((a, b) => a.frameIndex - b.frameIndex);
  if (sorted.length <= 1) {
    return { ...tracklet, observations: sorted };
  }

  const filled: TrackObservation[] = [];

  for (let i = 0; i < sorted.length; i++) {
    const obs0 = sorted[i];
    if (!obs0) continue;
    filled.push(obs0);

    const obs1 = sorted[i + 1];
    if (!obs1) continue;

    const frameGap = obs1.frameIndex - obs0.frameIndex;
    if (frameGap <= 1) continue;

    const dtSec = Math.max(1e-4, (obs1.ptsUs - obs0.ptsUs) / 1e6);
    const dx = obs1.cx - obs0.cx;
    const dy = obs1.cy - obs0.cy;

    // Clamp Hermite tangents to avoid spline overshoot on noisy detections
    const maxTangentX = Math.max(2.5 * Math.abs(dx), 2.0 * Math.max(obs0.w, obs1.w));
    const maxTangentY = Math.max(2.5 * Math.abs(dy), 2.0 * Math.max(obs0.h, obs1.h));
    const m0x = clamp(obs0.vx * dtSec, -maxTangentX, maxTangentX);
    const m1x = clamp(obs1.vx * dtSec, -maxTangentX, maxTangentX);
    const m0y = clamp(obs0.vy * dtSec, -maxTangentY, maxTangentY);
    const m1y = clamp(obs1.vy * dtSec, -maxTangentY, maxTangentY);

    for (let f = obs0.frameIndex + 1; f < obs1.frameIndex; f++) {
      const tf =
        frameTimestampsUs && frameTimestampsUs[f] !== undefined
          ? (frameTimestampsUs[f] as number)
          : Math.round(obs0.ptsUs + ((obs1.ptsUs - obs0.ptsUs) * (f - obs0.frameIndex)) / frameGap);

      const s = clamp01((tf - obs0.ptsUs) / Math.max(1, obs1.ptsUs - obs0.ptsUs));
      const s2 = s * s;
      const s3 = s2 * s;

      // Cubic Hermite basis functions
      const h00 = 2 * s3 - 3 * s2 + 1;
      const h10 = s3 - 2 * s2 + s;
      const h01 = -2 * s3 + 3 * s2;
      const h11 = s3 - s2;

      // First derivatives for instantaneous velocity
      const dh00 = 6 * s2 - 6 * s;
      const dh10 = 3 * s2 - 4 * s + 1;
      const dh01 = -6 * s2 + 6 * s;
      const dh11 = 3 * s2 - 2 * s;

      const cx = clamp01(h00 * obs0.cx + h10 * m0x + h01 * obs1.cx + h11 * m1x);
      const cy = clamp01(h00 * obs0.cy + h10 * m0y + h01 * obs1.cy + h11 * m1y);
      const vx = (dh00 * obs0.cx + dh10 * m0x + dh01 * obs1.cx + dh11 * m1x) / dtSec;
      const vy = (dh00 * obs0.cy + dh10 * m0y + dh01 * obs1.cy + dh11 * m1y) / dtSec;

      const baseW = (1 - s) * obs0.w + s * obs1.w;
      const baseH = (1 - s) * obs0.h + s * obs1.h;

      const distFromObserved = Math.min(f - obs0.frameIndex, obs1.frameIndex - f);
      const expansion = Math.min(
        TRACKING_CONFIG.MAX_GAP_EXPANSION,
        1 + TRACKING_CONFIG.GAP_EXPANSION_PER_FRAME * distFromObserved,
      );

      filled.push({
        frameIndex: f,
        ptsUs: tf,
        cx,
        cy,
        w: Math.min(1, baseW * expansion),
        h: Math.min(1, baseH * expansion),
        vx,
        vy,
        conf: Math.min(obs0.conf, obs1.conf) * 0.8,
        source: 'interpolated',
      });
    }
  }

  return {
    ...tracklet,
    observations: filled,
  };
}

/**
 * Velocity-adaptive anisotropic motion-blur expansion capped at 0.5x box size:
 *   w' = w + min(shutter * |vx|, 0.5 * w)
 *   h' = h + min(shutter * |vy|, 0.5 * h)
 */
export function applyMotionBlurExpansion(
  obs: TrackObservation,
  shutterSec: number = TRACKING_CONFIG.MOTION_BLUR_SHUTTER_SEC,
): TrackObservation {
  const expandW = Math.min(
    shutterSec * Math.abs(obs.vx),
    TRACKING_CONFIG.MAX_MOTION_BLUR_BOX_RATIO * obs.w,
  );
  const expandH = Math.min(
    shutterSec * Math.abs(obs.vy),
    TRACKING_CONFIG.MAX_MOTION_BLUR_BOX_RATIO * obs.h,
  );
  const newW = Math.min(1, obs.w + expandW);
  const newH = Math.min(1, obs.h + expandH);
  return {
    ...obs,
    w: newW,
    h: newH,
  };
}

export interface SceneFrameRange {
  startFrame: number;
  endFrame: number;
}

/**
 * Adds Pre-Roll (150ms) and Post-Roll (200ms) anti-leak padding to a tracklet,
 * strictly clamped to the tracklet's scene boundaries and normalized [0..1] bounds.
 */
export function applyPrePostRollPadding(
  tracklet: Tracklet,
  sceneRange: SceneFrameRange,
  frameTimestampsUs: readonly number[],
  preRollSec: number = TRACKING_CONFIG.PRE_ROLL_SEC,
  postRollSec: number = TRACKING_CONFIG.POST_ROLL_SEC,
): Tracklet {
  if (tracklet.observations.length === 0) return tracklet;
  const sorted = [...tracklet.observations].sort((a, b) => a.frameIndex - b.frameIndex);
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  if (!first || !last) return tracklet;

  const preObs: TrackObservation[] = [];
  const startLimit = Math.max(0, sceneRange.startFrame);
  for (let f = first.frameIndex - 1; f >= startLimit; f--) {
    const tf = frameTimestampsUs[f];
    if (tf === undefined) break;
    const dtBack = (first.ptsUs - tf) / 1e6;
    if (dtBack < 0 || dtBack > preRollSec + 1e-6) break;

    const steps = first.frameIndex - f;
    const exp = Math.min(
      TRACKING_CONFIG.MAX_GAP_EXPANSION,
      1 + TRACKING_CONFIG.GAP_EXPANSION_PER_FRAME * steps,
    );
    const predCx = clamp01(first.cx - first.vx * dtBack * 0.5);
    const predCy = clamp01(first.cy - first.vy * dtBack * 0.5);
    const w = Math.min(1, first.w * exp);
    const h = Math.min(1, first.h * exp);

    // Clamp box edges strictly within [0..1]
    const x1 = clamp01(predCx - 0.5 * w);
    const y1 = clamp01(predCy - 0.5 * h);
    const x2 = clamp01(predCx + 0.5 * w);
    const y2 = clamp01(predCy + 0.5 * h);

    preObs.push({
      frameIndex: f,
      ptsUs: tf,
      cx: 0.5 * (x1 + x2),
      cy: 0.5 * (y1 + y2),
      w: Math.max(1e-4, x2 - x1),
      h: Math.max(1e-4, y2 - y1),
      vx: first.vx,
      vy: first.vy,
      conf: first.conf * 0.7,
      source: 'padded',
    });
  }
  preObs.reverse();

  const postObs: TrackObservation[] = [];
  const endLimit = Math.min(frameTimestampsUs.length - 1, sceneRange.endFrame);
  for (let f = last.frameIndex + 1; f <= endLimit; f++) {
    const tf = frameTimestampsUs[f];
    if (tf === undefined) break;
    const dtFwd = (tf - last.ptsUs) / 1e6;
    if (dtFwd < 0 || dtFwd > postRollSec + 1e-6) break;

    const steps = f - last.frameIndex;
    const exp = Math.min(
      TRACKING_CONFIG.MAX_GAP_EXPANSION,
      1 + TRACKING_CONFIG.GAP_EXPANSION_PER_FRAME * steps,
    );
    const predCx = clamp01(last.cx + last.vx * dtFwd * 0.5);
    const predCy = clamp01(last.cy + last.vy * dtFwd * 0.5);
    const w = Math.min(1, last.w * exp);
    const h = Math.min(1, last.h * exp);

    const x1 = clamp01(predCx - 0.5 * w);
    const y1 = clamp01(predCy - 0.5 * h);
    const x2 = clamp01(predCx + 0.5 * w);
    const y2 = clamp01(predCy + 0.5 * h);

    postObs.push({
      frameIndex: f,
      ptsUs: tf,
      cx: 0.5 * (x1 + x2),
      cy: 0.5 * (y1 + y2),
      w: Math.max(1e-4, x2 - x1),
      h: Math.max(1e-4, y2 - y1),
      vx: last.vx,
      vy: last.vy,
      conf: last.conf * 0.7,
      source: 'padded',
    });
  }

  return {
    ...tracklet,
    observations: [...preObs, ...sorted, ...postObs],
  };
}

function clampEnvelopeSpan(
  envStart: number,
  envEnd: number,
  origStart: number,
  origEnd: number,
  maxSpan: number,
): [number, number] {
  const curSpan = envEnd - envStart;
  if (curSpan <= maxSpan) {
    return [envStart, envEnd];
  }
  const origSpan = origEnd - origStart;
  const targetSpan = Math.max(maxSpan, origSpan);
  const excess = curSpan - targetSpan;
  if (excess <= 0) {
    return [envStart, envEnd];
  }

  const leftSlack = Math.max(0, origStart - envStart);
  const rightSlack = Math.max(0, envEnd - origEnd);
  const totalSlack = leftSlack + rightSlack;
  if (totalSlack <= 1e-9) {
    return [origStart, origEnd];
  }

  const trimLeft = Math.min(leftSlack, excess * (leftSlack / totalSlack));
  const trimRight = Math.min(rightSlack, excess * (rightSlack / totalSlack));
  return [envStart + trimLeft, envEnd - trimRight];
}

/**
 * Smooths a tracklet using One-Euro Filters with jump snap and a strict
 * **Envelope Clamp** invariant capped at 1.45x box size:
 * - Resets the 4 filters if smoothed center lags by > max(0.6 * dim, 0.08)
 * - Guarantees every smoothed box contains the original observed box while
 *   preventing whip-pan/stitch giant-oval inflation.
 */
export function smoothTrackletWithEnvelopeClamp(
  tracklet: Tracklet,
  minCutoff: number = TRACKING_CONFIG.ONE_EURO_MIN_CUTOFF,
  beta: number = TRACKING_CONFIG.ONE_EURO_BETA,
  dCutoff: number = TRACKING_CONFIG.ONE_EURO_D_CUTOFF,
): Tracklet {
  if (tracklet.observations.length === 0) return tracklet;

  const sorted = [...tracklet.observations].sort((a, b) => a.frameIndex - b.frameIndex);
  const fCx = new OneEuroFilter1D(minCutoff, beta, dCutoff);
  const fCy = new OneEuroFilter1D(minCutoff, beta, dCutoff);
  const fW = new OneEuroFilter1D(minCutoff, beta, dCutoff);
  const fH = new OneEuroFilter1D(minCutoff, beta, dCutoff);

  const smoothed: TrackObservation[] = [];
  let prevPtsUs: number | null = null;

  for (let i = 0; i < sorted.length; i++) {
    const obs = sorted[i];
    if (!obs) continue;

    const dt = prevPtsUs === null ? 1 / 30 : clamp((obs.ptsUs - prevPtsUs) / 1e6, 0.001, 0.25);
    prevPtsUs = obs.ptsUs;

    let smCx = fCx.filter(obs.cx, dt);
    let smCy = fCy.filter(obs.cy, dt);
    let smW = Math.max(1e-4, fW.filter(obs.w, dt));
    let smH = Math.max(1e-4, fH.filter(obs.h, dt));

    // Jump snap: reset filters on abrupt whip-pans / stitches so masks never bloat across the frame
    const jumpThreshX = Math.max(
      TRACKING_CONFIG.ONE_EURO_JUMP_SNAP_BOX_RATIO * obs.w,
      TRACKING_CONFIG.ONE_EURO_JUMP_SNAP_MIN,
    );
    const jumpThreshY = Math.max(
      TRACKING_CONFIG.ONE_EURO_JUMP_SNAP_BOX_RATIO * obs.h,
      TRACKING_CONFIG.ONE_EURO_JUMP_SNAP_MIN,
    );
    if (Math.abs(smCx - obs.cx) > jumpThreshX || Math.abs(smCy - obs.cy) > jumpThreshY) {
      fCx.reset();
      fCy.reset();
      fW.reset();
      fH.reset();
      smCx = fCx.filter(obs.cx, dt);
      smCy = fCy.filter(obs.cy, dt);
      smW = Math.max(1e-4, fW.filter(obs.w, dt));
      smH = Math.max(1e-4, fH.filter(obs.h, dt));
    }

    const origX1 = clamp01(obs.cx - 0.5 * obs.w);
    const origY1 = clamp01(obs.cy - 0.5 * obs.h);
    const origX2 = clamp01(obs.cx + 0.5 * obs.w);
    const origY2 = clamp01(obs.cy + 0.5 * obs.h);

    const smX1 = clamp01(smCx - 0.5 * smW);
    const smY1 = clamp01(smCy - 0.5 * smH);
    const smX2 = clamp01(smCx + 0.5 * smW);
    const smY2 = clamp01(smCy + 0.5 * smH);

    // Strict Envelope Clamp with 1.45x max containment width/height cap
    const maxW = TRACKING_CONFIG.ONE_EURO_MAX_CONTAINMENT_MULTIPLIER * Math.max(obs.w, smW);
    const maxH = TRACKING_CONFIG.ONE_EURO_MAX_CONTAINMENT_MULTIPLIER * Math.max(obs.h, smH);

    const [envX1, envX2] = clampEnvelopeSpan(
      Math.min(origX1, smX1),
      Math.max(origX2, smX2),
      origX1,
      origX2,
      maxW,
    );
    const [envY1, envY2] = clampEnvelopeSpan(
      Math.min(origY1, smY1),
      Math.max(origY2, smY2),
      origY1,
      origY2,
      maxH,
    );

    smoothed.push({
      ...obs,
      cx: 0.5 * (envX1 + envX2),
      cy: 0.5 * (envY1 + envY2),
      w: Math.max(1e-4, envX2 - envX1),
      h: Math.max(1e-4, envY2 - envY1),
    });
  }

  return {
    ...tracklet,
    observations: smoothed,
  };
}

export const MANUAL_OVERRIDE_MARGIN_FACTOR = 1.06;

/**
 * Converts a user-drawn `ManualOverride` into a `MosaicMaskItem` with a consistent
 * 1.06x outward safety margin (clamped to [0..1]) so Step 2 preview and Pass 2
 * export match 1:1 with zero corner/margin shrink.
 */
export function manualOverrideToMosaicMask(
  ov: ManualOverride,
  trackId = -1,
): MosaicMaskItem {
  const x1 = clamp01(Math.min(ov.box.x1, ov.box.x2));
  const y1 = clamp01(Math.min(ov.box.y1, ov.box.y2));
  const x2 = clamp01(Math.max(ov.box.x1, ov.box.x2));
  const y2 = clamp01(Math.max(ov.box.y1, ov.box.y2));
  const bw = Math.max(1e-4, x2 - x1);
  const bh = Math.max(1e-4, y2 - y1);

  return {
    cx: clamp01(0.5 * (x1 + x2)),
    cy: clamp01(0.5 * (y1 + y2)),
    rx: clamp(0.5 * bw * MANUAL_OVERRIDE_MARGIN_FACTOR, 1e-4, 0.5),
    ry: clamp(0.5 * bh * MANUAL_OVERRIDE_MARGIN_FACTOR, 1e-4, 0.5),
    baseHeadW: bw,
    trackId,
    source: 'manual',
    conf: 1.0,
  };
}

/**
 * Builds per-frame `Map<number, MosaicMaskItem[]>` applying `MOSAIC_DEFAULTS`
 * base anatomical padding (+20% X, +25% top, +20% bottom) * `scalePct / 100`,
 * plus `ManualOverride[]` (`add` / `exclude`).
 */
export function buildPerFrameMosaicMasks(
  tracklets: readonly Tracklet[],
  settings: MosaicSettings,
  frameTimestampsUs: readonly number[],
  manualOverrides: readonly ManualOverride[] = [],
  baseHeadWidthsByTrackFrame?: ReadonlyMap<string, number>,
): Map<number, MosaicMaskItem[]> {
  const masksByFrame = new Map<number, MosaicMaskItem[]>();
  const scale = clamp(
    settings.scalePct,
    MOSAIC_DEFAULTS.MIN_SCALE_PCT,
    MOSAIC_DEFAULTS.MAX_SCALE_PCT,
  ) / 100;

  for (let t = 0; t < tracklets.length; t++) {
    const tracklet = tracklets[t];
    if (!tracklet) continue;

    for (let i = 0; i < tracklet.observations.length; i++) {
      const obs = tracklet.observations[i];
      if (!obs) continue;

      const baseHeadW =
        baseHeadWidthsByTrackFrame?.get(`${tracklet.id}:${obs.frameIndex}`) ?? obs.w;

      // Apply base anatomical padding around head box before user scalePct
      const padX1 = obs.cx - obs.w * (0.5 + MOSAIC_DEFAULTS.BASE_PAD_X_RATIO);
      const padX2 = obs.cx + obs.w * (0.5 + MOSAIC_DEFAULTS.BASE_PAD_X_RATIO);
      const padY1 = obs.cy - obs.h * (0.5 + MOSAIC_DEFAULTS.BASE_PAD_TOP_RATIO);
      const padY2 = obs.cy + obs.h * (0.5 + MOSAIC_DEFAULTS.BASE_PAD_BOTTOM_RATIO);

      const paddedCx = clamp01(0.5 * (padX1 + padX2));
      const paddedCy = clamp01(0.5 * (padY1 + padY2));
      const rx = clamp(0.5 * (padX2 - padX1) * scale, 1e-4, 0.75);
      const ry = clamp(0.5 * (padY2 - padY1) * scale, 1e-4, 0.75);

      const item: MosaicMaskItem = {
        cx: paddedCx,
        cy: paddedCy,
        rx,
        ry,
        baseHeadW,
        trackId: tracklet.id,
        source: obs.source,
        conf: obs.conf,
      };

      const existing = masksByFrame.get(obs.frameIndex);
      if (existing) {
        existing.push(item);
      } else {
        masksByFrame.set(obs.frameIndex, [item]);
      }
    }
  }

  // Apply manual overrides (exclude first, then add so manual adds are preserved)
  if (manualOverrides.length > 0) {
    const excludeOverrides = manualOverrides.filter((o) => o.action === 'exclude');
    const addOverrides = manualOverrides.filter((o) => o.action === 'add');

    for (let f = 0; f < frameTimestampsUs.length; f++) {
      const ptsUs = frameTimestampsUs[f];
      if (ptsUs === undefined) continue;
      const timeSec = ptsUs / 1e6;

      if (excludeOverrides.length > 0) {
        const items = masksByFrame.get(f);
        if (items && items.length > 0) {
          const kept = items.filter((item) => {
            const itemBox: NormalizedBox = {
              x1: item.cx - item.rx,
              y1: item.cy - item.ry,
              x2: item.cx + item.rx,
              y2: item.cy + item.ry,
            };
            for (let k = 0; k < excludeOverrides.length; k++) {
              const ov = excludeOverrides[k];
              if (!ov || timeSec < ov.startSec || timeSec > ov.endSec) continue;
              const centerInside =
                item.cx >= ov.box.x1 &&
                item.cx <= ov.box.x2 &&
                item.cy >= ov.box.y1 &&
                item.cy <= ov.box.y2;
              if (centerInside || computeBoxIoU(itemBox, ov.box) >= 0.3) {
                return false;
              }
            }
            return true;
          });
          masksByFrame.set(f, kept);
        }
      }

      for (let k = 0; k < addOverrides.length; k++) {
        const ov = addOverrides[k];
        if (!ov || timeSec < ov.startSec || timeSec > ov.endSec) continue;
        const manualItem = manualOverrideToMosaicMask(ov, -(k + 1));
        const existing = masksByFrame.get(f);
        if (existing) {
          existing.push(manualItem);
        } else {
          masksByFrame.set(f, [manualItem]);
        }
      }
    }
  }

  return masksByFrame;
}

/**
 * Extracts temporally deduplicated `UncertainMoment[]` for pre-export human review:
 * - `body_prior_only`: frames rescued solely via upper-body prior
 * - `scene_cut`: hard scene cuts with nearby tracked heads
 * - `low_confidence`: frames with low-confidence detections below the high-conf threshold
 */
export function extractUncertainMoments(
  tracklets: readonly Tracklet[],
  frameTimestampsUs: readonly number[],
  sceneCutFrames: readonly number[] = [],
  sensitivity: MosaicSettings['sensitivity'] = 'standard',
  minGapBetweenMomentsSec = 1.0,
  maxMoments = 24,
): UncertainMoment[] {
  const highConfThresh =
    sensitivity === 'sports_high'
      ? TRACKING_CONFIG.HIGH_SENSITIVITY_HIGH_CONF
      : TRACKING_CONFIG.HIGH_CONF_THRESHOLD;

  const byFrame = new Map<
    number,
    {
      hasBodyPrior: boolean;
      hasLowConf: boolean;
      boxes: NormalizedBox[];
      minConf: number;
    }
  >();

  for (let t = 0; t < tracklets.length; t++) {
    const tracklet = tracklets[t];
    if (!tracklet) continue;
    for (let i = 0; i < tracklet.observations.length; i++) {
      const obs = tracklet.observations[i];
      if (!obs) continue;
      const box: NormalizedBox = {
        x1: clamp01(obs.cx - 0.5 * obs.w),
        y1: clamp01(obs.cy - 0.5 * obs.h),
        x2: clamp01(obs.cx + 0.5 * obs.w),
        y2: clamp01(obs.cy + 0.5 * obs.h),
      };

      let entry = byFrame.get(obs.frameIndex);
      if (!entry) {
        entry = { hasBodyPrior: false, hasLowConf: false, boxes: [], minConf: 1 };
        byFrame.set(obs.frameIndex, entry);
      }
      entry.boxes.push(box);
      if (obs.conf < entry.minConf) entry.minConf = obs.conf;
      if (obs.source === 'body_prior') {
        entry.hasBodyPrior = true;
      } else if (obs.source === 'detected' && obs.conf < highConfThresh) {
        entry.hasLowConf = true;
      }
    }
  }

  const rawCandidates: Array<UncertainMoment & { priority: number }> = [];

  // 1. Scene cuts with nearby tracks (within +/- 8 frames)
  for (let i = 0; i < sceneCutFrames.length; i++) {
    const cutFrame = sceneCutFrames[i];
    if (cutFrame === undefined) continue;
    const ptsUs = frameTimestampsUs[cutFrame];
    if (ptsUs === undefined) continue;

    const nearbyBoxes: NormalizedBox[] = [];
    for (let offset = -8; offset <= 8; offset++) {
      const entry = byFrame.get(cutFrame + offset);
      if (entry && entry.boxes.length > 0) {
        nearbyBoxes.push(...entry.boxes);
        break;
      }
    }
    if (nearbyBoxes.length > 0) {
      rawCandidates.push({
        frameIndex: cutFrame,
        timeSec: ptsUs / 1e6,
        reason: 'scene_cut',
        boxes: nearbyBoxes,
        priority: 3,
      });
    }
  }

  // 2. Body-prior-only & low-confidence frames
  for (const [frameIndex, info] of byFrame) {
    const ptsUs = frameTimestampsUs[frameIndex];
    if (ptsUs === undefined) continue;
    if (info.hasBodyPrior) {
      rawCandidates.push({
        frameIndex,
        timeSec: ptsUs / 1e6,
        reason: 'body_prior_only',
        boxes: info.boxes,
        priority: 2,
      });
    } else if (info.hasLowConf) {
      rawCandidates.push({
        frameIndex,
        timeSec: ptsUs / 1e6,
        reason: 'low_confidence',
        boxes: info.boxes,
        priority: 1 - info.minConf,
      });
    }
  }

  rawCandidates.sort((a, b) => a.timeSec - b.timeSec);

  // Temporally deduplicate within minGapBetweenMomentsSec per reason
  const selected: UncertainMoment[] = [];
  const lastTimeByReason = new Map<UncertainMoment['reason'], number>();

  for (let i = 0; i < rawCandidates.length && selected.length < maxMoments; i++) {
    const cand = rawCandidates[i];
    if (!cand) continue;
    const lastT = lastTimeByReason.get(cand.reason);
    if (lastT !== undefined && cand.timeSec - lastT < minGapBetweenMomentsSec) {
      continue;
    }
    lastTimeByReason.set(cand.reason, cand.timeSec);
    selected.push({
      frameIndex: cand.frameIndex,
      timeSec: cand.timeSec,
      reason: cand.reason,
      boxes: cand.boxes,
    });
  }

  return selected;
}

export interface BidirectionalPostInput {
  tracklets: readonly Tracklet[];
  frameTimestampsUs: readonly number[];
  /** Per-frame sceneId (length === frameTimestampsUs.length). Derived if omitted. */
  frameSceneIds?: readonly number[];
  /** Frame indices where scene cuts occurred */
  sceneCutFrames?: readonly number[];
  settings: MosaicSettings;
  manualOverrides?: readonly ManualOverride[];
  /** When true, skips re-running stitchAndConfirmTracklets (caller already confirmed tracklets) */
  prepared?: boolean;
  /** Optional track IDs excluded by the pre-export Track Review Modal */
  excludedTrackIds?: Iterable<number>;
}

export type BidirectionalPostOptions = BidirectionalPostInput;

export interface BidirectionalPostResult {
  stitchedTracklets: Tracklet[];
  processedTracklets: Tracklet[];
  masksByFrame: Map<number, MosaicMaskItem[]>;
  uncertainMoments: UncertainMoment[];
  droppedTracklets: TrackSummary[];
}

/**
 * Helper to derive timeline metadata arrays from Pass 1 FrameAnalysisRecord[].
 */
export function extractTimelineFromRecords(records: readonly FrameAnalysisRecord[]): {
  frameTimestampsUs: number[];
  frameSceneIds: number[];
  sceneCutFrames: number[];
} {
  const frameTimestampsUs: number[] = [];
  const frameSceneIds: number[] = [];
  const sceneCutFrames: number[] = [];

  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    if (!r) continue;
    frameTimestampsUs.push(r.ptsUs);
    frameSceneIds.push(r.sceneId);
    if (r.isSceneCut) {
      sceneCutFrames.push(r.frameIndex);
    }
  }
  return { frameTimestampsUs, frameSceneIds, sceneCutFrames };
}

function computeSceneRanges(
  frameCount: number,
  frameSceneIds: readonly number[] | undefined,
  tracklets: readonly Tracklet[],
): Map<number, SceneFrameRange> {
  const ranges = new Map<number, SceneFrameRange>();
  if (frameSceneIds && frameSceneIds.length > 0) {
    for (let f = 0; f < frameSceneIds.length; f++) {
      const sid = frameSceneIds[f];
      if (sid === undefined) continue;
      const existing = ranges.get(sid);
      if (!existing) {
        ranges.set(sid, { startFrame: f, endFrame: f });
      } else {
        if (f < existing.startFrame) existing.startFrame = f;
        if (f > existing.endFrame) existing.endFrame = f;
      }
    }
    return ranges;
  }

  // Fallback inference when frameSceneIds is omitted
  const seenScenes = new Set<number>();
  for (let i = 0; i < tracklets.length; i++) {
    const t = tracklets[i];
    if (!t) continue;
    seenScenes.add(t.sceneId);
    for (let j = 0; j < t.observations.length; j++) {
      const obs = t.observations[j];
      if (!obs) continue;
      const existing = ranges.get(t.sceneId);
      if (!existing) {
        ranges.set(t.sceneId, { startFrame: obs.frameIndex, endFrame: obs.frameIndex });
      } else {
        if (obs.frameIndex < existing.startFrame) existing.startFrame = obs.frameIndex;
        if (obs.frameIndex > existing.endFrame) existing.endFrame = obs.frameIndex;
      }
    }
  }

  if (seenScenes.size <= 1) {
    const onlyScene = seenScenes.values().next().value ?? 0;
    ranges.set(onlyScene, { startFrame: 0, endFrame: Math.max(0, frameCount - 1) });
  }
  return ranges;
}

/**
 * Full Pass 1.5 Global Bidirectional Post-Processing pipeline:
 * 1. Forward-backward Tracklet Stitching (per sceneId, never across scene cuts)
 * 2. Cubic Hermite gap interpolation + uncertainty box expansion
 * 3. Pre-roll (150ms) & Post-roll (200ms) anti-leak padding clamped to scene boundaries
 * 4. Velocity-adaptive anisotropic motion-blur expansion
 * 5. One-Euro Filter smoothing with strict Envelope Clamp
 * 6. Per-frame MosaicMaskItem[] generation with anatomical padding + manual overrides
 * 7. UncertainMoment[] extraction for pre-export human review
 */
export function runBidirectionalPostProcessing(
  input: BidirectionalPostInput,
): BidirectionalPostResult {
  const {
    tracklets,
    frameTimestampsUs,
    frameSceneIds,
    sceneCutFrames = [],
    settings,
    manualOverrides = [],
    prepared = false,
    excludedTrackIds,
  } = input;

  // 1. Stitch & confirm tracklets strictly within each sceneId (unless caller already prepared them)
  let baseTracklets: Tracklet[];
  let droppedTracklets: TrackSummary[] = [];
  if (prepared) {
    baseTracklets = tracklets.map((t) => ({
      ...t,
      observations: [...t.observations].sort((a, b) => a.frameIndex - b.frameIndex),
    }));
  } else {
    const confirmedRes = stitchAndConfirmTracklets(tracklets, {
      minTrackHits: settings.minTrackHits,
      minTrackMeanConf: settings.minTrackMeanConf,
      strongTrackPeakConf: settings.strongTrackPeakConf,
      manualOverrides,
    });
    baseTracklets = confirmedRes.confirmed;
    droppedTracklets = confirmedRes.dropped;
  }

  // Filter out track IDs manually excluded via Track Review Modal
  const excludedSet = excludedTrackIds ? new Set<number>(excludedTrackIds) : null;
  const stitchedTracklets =
    excludedSet && excludedSet.size > 0
      ? baseTracklets.filter((t) => !excludedSet.has(t.id))
      : baseTracklets;

  // Determine exact frame boundaries for every scene
  const sceneRanges = computeSceneRanges(frameTimestampsUs.length, frameSceneIds, stitchedTracklets);

  // Record base head widths before motion-blur/envelope expansion for adaptive coarseness
  const baseHeadWidths = new Map<string, number>();

  // 2-5. Interpolate gaps -> Pre/Post-roll -> Motion-blur expansion -> One-Euro with Envelope Clamp
  const processedTracklets: Tracklet[] = [];
  for (let i = 0; i < stitchedTracklets.length; i++) {
    const stitched = stitchedTracklets[i];
    if (!stitched || stitched.observations.length === 0) continue;

    const interpolated = interpolateTrackletGaps(stitched, frameTimestampsUs);
    const range = sceneRanges.get(interpolated.sceneId) ?? {
      startFrame: 0,
      endFrame: Math.max(0, frameTimestampsUs.length - 1),
    };
    const padded = applyPrePostRollPadding(interpolated, range, frameTimestampsUs);

    for (let j = 0; j < padded.observations.length; j++) {
      const obs = padded.observations[j];
      if (obs) {
        baseHeadWidths.set(`${padded.id}:${obs.frameIndex}`, obs.w);
      }
    }

    const blurExpanded: Tracklet = {
      ...padded,
      observations: padded.observations.map((o) => applyMotionBlurExpansion(o)),
    };

    const smoothed = smoothTrackletWithEnvelopeClamp(blurExpanded);
    processedTracklets.push(smoothed);
  }

  // 6. Build per-frame mosaic masks with anatomical padding, scalePct, and manual overrides
  const masksByFrame = buildPerFrameMosaicMasks(
    processedTracklets,
    settings,
    frameTimestampsUs,
    manualOverrides,
    baseHeadWidths,
  );

  // 7. Extract uncertain moments for pre-export human review
  const uncertainMoments = extractUncertainMoments(
    stitchedTracklets,
    frameTimestampsUs,
    sceneCutFrames,
    settings.sensitivity,
  );

  return {
    stitchedTracklets,
    processedTracklets,
    masksByFrame,
    uncertainMoments,
    droppedTracklets,
  };
}
