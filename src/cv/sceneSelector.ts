import type { FilmstripSample } from '../types/domain.ts';

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function getTopHeadConfidence(sample: FilmstripSample): number {
  let best = 0;
  for (let i = 0; i < sample.detections.length; i++) {
    const d = sample.detections[i];
    if (!d) continue;
    const weight = d.source === 'body_prior' ? 0.65 : 1.0;
    const val = d.conf * weight;
    if (val > best) best = val;
  }
  return best;
}

function getAvgConfidence(sample: FilmstripSample): number {
  if (sample.detections.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < sample.detections.length; i++) {
    sum += sample.detections[i]?.conf ?? 0;
  }
  return sum / sample.detections.length;
}

function getMinHeadWidthRatio(sample: FilmstripSample): number {
  if (sample.detections.length === 0) return sample.maxHeadRatio;
  let minW = Number.POSITIVE_INFINITY;
  for (let i = 0; i < sample.detections.length; i++) {
    const d = sample.detections[i];
    if (!d) continue;
    const w = Math.max(0, d.x2 - d.x1);
    if (w > 0 && w < minW) minW = w;
  }
  return Number.isFinite(minW) ? minW : sample.maxHeadRatio;
}

/**
 * Estimates oblique / non-frontal angle diversity:
 * Rewards scenes with pure `head` / `body_prior` detections (side/back views) or
 * wider aspect-ratio variance across detected heads.
 */
function getAngleDiversityBonus(sample: FilmstripSample): number {
  if (sample.detections.length === 0) return 0;
  let headOnlyCount = 0;
  let faceCount = 0;
  let aspectSum = 0;

  for (let i = 0; i < sample.detections.length; i++) {
    const d = sample.detections[i];
    if (!d) continue;
    if (d.source === 'head' || d.source === 'body_prior') headOnlyCount++;
    if (d.source === 'face') faceCount++;
    const w = Math.max(1e-4, d.x2 - d.x1);
    const h = Math.max(1e-4, d.y2 - d.y1);
    aspectSum += Math.abs(w / h - 0.85);
  }

  const nonFrontalRatio = headOnlyCount / sample.detections.length;
  const meanAspectSkew = Math.min(1, aspectSum / sample.detections.length);
  const obliqueSignal = faceCount === 0 && headOnlyCount > 0 ? 0.35 : 0.15 * nonFrontalRatio;
  return obliqueSignal + 0.15 * meanAspectSkew;
}

function pickClosestToTime(samples: readonly FilmstripSample[], targetSec: number): FilmstripSample {
  let best = samples[0]!;
  let bestDist = Math.abs(best.timeSec - targetSec);
  for (let i = 1; i < samples.length; i++) {
    const s = samples[i];
    if (!s) continue;
    const d = Math.abs(s.timeSec - targetSec);
    if (d < bestDist) {
      bestDist = d;
      best = s;
    }
  }
  return best;
}

/**
 * Automatically selects 2 representative preview scenes for parameter tuning:
 * - Scene 1: Maximizes `maxHeadRatio` & confidence (close-up worst-case identifiability).
 * - Scene 2: At least `max(0.15 * durationSec, 3.0)` seconds away; prioritizes
 *   multi-person, smaller/distant heads, and oblique angles, with graceful fallback
 *   for 0-face or static videos.
 */
export function selectRepresentativeTwoScenes(
  samples: FilmstripSample[],
  durationSec: number,
): [FilmstripSample, FilmstripSample] {
  if (samples.length === 0) {
    throw new Error('selectRepresentativeTwoScenes requires at least one FilmstripSample.');
  }
  const firstSample = samples[0]!;
  if (samples.length === 1) {
    return [firstSample, firstSample];
  }

  const safeDuration = Math.max(
    0,
    durationSec,
    samples.reduce((mx, s) => (s.timeSec > mx ? s.timeSec : mx), 0),
  );

  // --- Scene 1: Close-up worst-case identifiability ---
  const samplesWithHeads = samples.filter((s) => s.headCount > 0 || s.detections.length > 0);
  let scene1: FilmstripSample;

  if (samplesWithHeads.length === 0) {
    // 0-face video fallback: pick a clean frame near ~20% of duration
    scene1 = pickClosestToTime(samples, safeDuration * 0.2);
  } else {
    let best1 = samplesWithHeads[0]!;
    let bestScore1 = -1;

    for (let i = 0; i < samplesWithHeads.length; i++) {
      const s = samplesWithHeads[i];
      if (!s) continue;
      const topConf = getTopHeadConfidence(s);
      const headRatio = Math.max(0, s.maxHeadRatio);
      // Dominant weight on close-up head size * confidence multiplier
      const score =
        headRatio * (0.55 + 0.45 * topConf) +
        0.04 * topConf +
        0.005 * Math.min(s.headCount, 4);
      if (score > bestScore1) {
        bestScore1 = score;
        best1 = s;
      }
    }
    scene1 = best1;
  }

  // --- Scene 2: Temporally separated diverse / multi-person / distant / oblique scene ---
  const minSeparation = Math.max(0.15 * safeDuration, 3.0);
  let eligible2 = samples.filter(
    (s) => s !== scene1 && Math.abs(s.timeSec - scene1.timeSec) >= minSeparation,
  );

  // Graceful fallback if video is shorter than minSeparation (e.g. 2s clip)
  if (eligible2.length === 0) {
    const others = samples.filter((s) => s !== scene1);
    if (others.length === 0) {
      return [scene1, scene1];
    }
    // Prefer candidates in the furthest temporal half away from scene1
    let maxDist = 0;
    for (let i = 0; i < others.length; i++) {
      const s = others[i];
      if (!s) continue;
      const dist = Math.abs(s.timeSec - scene1.timeSec);
      if (dist > maxDist) maxDist = dist;
    }
    eligible2 = others.filter((s) => Math.abs(s.timeSec - scene1.timeSec) >= maxDist * 0.6);
    if (eligible2.length === 0) eligible2 = others;
  }

  const eligible2WithHeads = eligible2.filter((s) => s.headCount > 0 || s.detections.length > 0);
  let scene2: FilmstripSample;

  if (eligible2WithHeads.length === 0) {
    // 0-face or no faces outside Scene 1 neighborhood: pick distant representative timestamp
    const targetTime =
      scene1.timeSec <= safeDuration * 0.5 ? safeDuration * 0.75 : safeDuration * 0.25;
    scene2 = pickClosestToTime(eligible2, targetTime);
  } else {
    let best2 = eligible2WithHeads[0]!;
    let bestScore2 = -1;

    for (let i = 0; i < eligible2WithHeads.length; i++) {
      const s = eligible2WithHeads[i];
      if (!s) continue;

      const count = Math.max(s.headCount, s.detections.length);
      const minHeadRatio = getMinHeadWidthRatio(s);
      const avgConf = getAvgConfidence(s);

      // 1. Multi-person priority
      const multiPersonScore = count >= 2 ? 1.2 + 0.35 * Math.min(count - 1, 5) : 0.2;

      // 2. Scale contrast vs Scene 1 (reward smaller / more distant heads)
      const scaleContrast =
        scene1.maxHeadRatio > 1e-4
          ? clamp01(1 - minHeadRatio / Math.max(scene1.maxHeadRatio, 1e-4))
          : 0.5;
      const distantHeadScore =
        minHeadRatio > 0 && minHeadRatio <= 0.14
          ? 0.55 + 0.45 * (1 - minHeadRatio / 0.14)
          : 0.15;

      // 3. Oblique / non-frontal angle diversity
      const angleScore = getAngleDiversityBonus(s);

      // 4. Temporal spread tie-breaker (for static videos, prefers well-separated frame)
      const temporalSpread =
        safeDuration > 1e-4
          ? clamp01(Math.abs(s.timeSec - scene1.timeSec) / safeDuration)
          : 0;

      const score2 =
        multiPersonScore +
        0.95 * scaleContrast +
        0.65 * distantHeadScore +
        0.5 * angleScore +
        0.35 * avgConf +
        0.15 * temporalSpread;

      if (score2 > bestScore2) {
        bestScore2 = score2;
        best2 = s;
      }
    }
    scene2 = best2;
  }

  return [scene1, scene2];
}
