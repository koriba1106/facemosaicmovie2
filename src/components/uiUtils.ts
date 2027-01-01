import { MEDIA_LIMITS, MOSAIC_DEFAULTS, TRACKING_CONFIG } from '../config/constants';
import type {
  CapabilityReport,
  ExecutionProviderTier,
  MosaicSettings,
  VideoMetadataSummary,
} from '../types/domain';
import type { AppErrorCode, SafeDiagnostics } from '../types/errors';

export const APP_VERSION = '1.0.0';

export function formatTimeSec(sec: number, showTenths = false): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const clamped = Math.max(0, sec);
  const mins = Math.floor(clamped / 60);
  const rem = clamped - mins * 60;
  if (showTenths) {
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    return `${mins}:${String(whole).padStart(2, '0')}.${tenths}`;
  }
  const whole = Math.floor(rem);
  return `${mins}:${String(whole).padStart(2, '0')}`;
}

export function formatEtaSec(sec: number | null): string {
  if (sec === null || !Number.isFinite(sec) || sec < 0) {
    return '計算中…';
  }
  const rounded = Math.ceil(sec);
  if (rounded < 60) {
    return `残り約 ${rounded}秒`;
  }
  const mins = Math.floor(rounded / 60);
  const rem = rounded % 60;
  return rem > 0 ? `残り約 ${mins}分${rem}秒` : `残り約 ${mins}分`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function getEffectiveDurationSec(meta: VideoMetadataSummary, trimToMaxDuration: boolean): number {
  if (trimToMaxDuration) {
    return Math.min(meta.durationSec, MEDIA_LIMITS.MAX_DURATION_SEC);
  }
  return meta.durationSec;
}

export function createDefaultSettings(
  isMobile: boolean,
  meta?: VideoMetadataSummary | null,
  trimToMaxDuration = false,
): MosaicSettings {
  const isOver1080p =
    meta !== null &&
    meta !== undefined &&
    Math.max(meta.displayWidth, meta.displayHeight) > 1920;

  return {
    scalePct: MOSAIC_DEFAULTS.DEFAULT_SCALE_PCT,
    coarseness: MOSAIC_DEFAULTS.DEFAULT_COARSENESS,
    sizingMode: 'adaptive',
    fixedTilePx: 24,
    style: 'irreversible_mosaic',
    sensitivity: 'standard',
    enableSportsTiling: false,
    keepAudio: true,
    outputResolutionCap: isMobile && isOver1080p ? '1080p' : 'original',
    trimToMaxDuration,
    minTrackHits: TRACKING_CONFIG.DEFAULT_MIN_TRACK_HITS,
    minTrackMeanConf: TRACKING_CONFIG.DEFAULT_MIN_TRACK_MEAN_CONF,
    strongTrackPeakConf: TRACKING_CONFIG.DEFAULT_STRONG_TRACK_PEAK_CONF,
    reviewTracksBeforeExport: true,
  };
}

export function getDeviceMemoryBucket(gb: number): string {
  if (!Number.isFinite(gb) || gb <= 0) return 'unknown';
  if (gb <= 2) return '<=2GB';
  if (gb <= 4) return '4GB';
  if (gb <= 8) return '8GB';
  return '>8GB';
}

export function buildSafeDiagnostics(
  errorCode: AppErrorCode,
  capabilities: CapabilityReport | null,
  activeInferenceTier?: ExecutionProviderTier,
  extra?: { stage?: string; errorHint?: string },
): SafeDiagnostics {
  return {
    appVersion: APP_VERSION,
    errorCode,
    ...(extra?.stage ? { stage: extra.stage } : {}),
    ...(extra?.errorHint ? { errorHint: extra.errorHint } : {}),
    pipelineTier: activeInferenceTier ?? capabilities?.recommendedInferenceTier ?? 'unknown',
    crossOriginIsolated: capabilities?.crossOriginIsolated ?? false,
    webCodecsSupported: capabilities?.webCodecsVideoSupported ?? false,
    webGpuSupported: capabilities?.webGpuSupported ?? false,
    deviceMemoryBucket: getDeviceMemoryBucket(capabilities?.deviceMemoryGb ?? 0),
  };
}

export function buildCleanExportFileName(originalName: string): string {
  const stripped = originalName.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_');
  const safeBase = stripped.length > 0 ? stripped.slice(0, 40) : 'video';
  return `facemosaic_${safeBase}_clean.mp4`;
}
