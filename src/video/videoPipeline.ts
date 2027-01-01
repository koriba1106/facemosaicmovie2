import {
  ALL_FORMATS,
  AudioSampleSink,
  AudioSampleSource,
  BlobSource,
  BufferTarget,
  CanvasSink,
  EncodedAudioPacketSource,
  EncodedPacket,
  EncodedPacketSink,
  EncodedVideoPacketSource,
  Input,
  MatroskaInputFormat,
  Mp4InputFormat,
  Mp4OutputFormat,
  Output,
  QuickTimeInputFormat,
  VideoSampleSink,
  WebMInputFormat,
} from 'mediabunny';
import type { InputAudioTrack, InputVideoTrack } from 'mediabunny';
import { CHECKPOINT_CONFIG, MEDIA_LIMITS } from '../config/constants';
import {
  extractTimelineFromRecords,
  runBidirectionalPostProcessing,
  stitchAndConfirmTracklets,
  summarizeTracklet,
} from '../cv/bidirectionalPost';
import { ByteTrackTracker } from '../cv/byteTrack';
import {
  CMC_LUMA_HEIGHT,
  CMC_LUMA_WIDTH,
  computeColorHistogram16,
  downsampleToLuma160x90,
  estimateCameraMotionAndSceneCut,
} from '../cv/cmcOpticalFlow';
import type { HeadDetectorBackend } from '../cv/deimv2Detector';
import { assertCleanMp4OrThrow } from '../security/mp4MetadataVerifier';
import type {
  CapabilityReport,
  ContainerFormat,
  Detection,
  ExecutionProviderTier,
  FilmstripSample,
  FrameAnalysisRecord,
  ManualOverride,
  MosaicMaskItem,
  MosaicSettings,
  ProcessingProgress,
  SensitivityMode,
  TrackSummary,
  Tracklet,
  UncertainMoment,
  VideoEngineTier,
  VideoMetadataSummary,
} from '../types/domain';
import { AppError } from '../types/errors';
import {
  computeOutputDimensions,
  selectAacEncoderConfig,
  selectH264EncoderConfig,
} from './capabilities';
import {
  IrreversibleMosaicRenderer,
  drawUprightTo2dContext,
  type VideoRotation,
} from './mosaicRenderer';

export interface Pass1AnalysisCache {
  fileKey: string;
  sensitivity: SensitivityMode;
  enableSportsTiling: boolean;
  trimToMaxDuration: boolean;
  frameRecords: FrameAnalysisRecord[];
  tracklets: Tracklet[];
  totalFrames: number;
  effectiveDurationSec: number;
  fpsEstimate: number;
}

export interface PipelineCheckpointEvent {
  stage: 'pass1' | 'pass2';
  completedSec: number;
  completedSegments: number;
  totalSegments: number;
}

export interface PipelineRunParams {
  file: File;
  meta: VideoMetadataSummary;
  settings: MosaicSettings;
  detector: HeadDetectorBackend;
  capabilities: CapabilityReport;
  manualOverrides?: ManualOverride[];
  cachedPass1?: Pass1AnalysisCache | null;
  disposeDetectorAfterPass1?: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: ProcessingProgress) => void;
  onCheckpoint?: (event: PipelineCheckpointEvent) => void;
  onReviewTracks?: (summaries: TrackSummary[]) => Promise<Set<number> | null>;
  wakeLockActive?: boolean;
}

export interface PipelineResult {
  outputBlob: Blob;
  outputWidth: number;
  outputHeight: number;
  frameCount: number;
  durationSec: number;
  audioMode: 'passthrough' | 'transcoded_aac' | 'stripped' | 'none';
  uncertainMoments: UncertainMoment[];
  pass1Cache: Pass1AnalysisCache;
  videoTier: VideoEngineTier;
  inferenceTier: ExecutionProviderTier;
}

const MAX_ENCODER_QUEUE_SIZE = 6;
const ANALYSIS_MAX_EDGE_PX = 640;
const PREVIEW_MAX_EDGE_PX = 1280;
const THUMB_MAX_EDGE_PX = 240;
const TRACK_REVIEW_THUMB_MAX_COUNT = 32;
const TRACK_REVIEW_DECODE_MAX_EDGE_PX = 960;
const TRACK_REVIEW_CROP_MAX_EDGE_PX = 200;

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new AppError('ERR_CANCELLED', { recoverable: true });
  }
}

function isDocumentHidden(): boolean {
  return typeof document !== 'undefined' && document.visibilityState === 'hidden';
}

function buildFileKey(file: File): string {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

function inferFormatFromFileName(fileName: string): ContainerFormat {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.mov') || lower.endsWith('.qt')) return 'mov';
  if (lower.endsWith('.webm')) return 'webm';
  if (lower.endsWith('.mkv')) return 'mkv';
  if (lower.endsWith('.avi')) return 'avi';
  return 'mp4';
}

function normalizeRotation(rot: number): VideoRotation {
  const normalized = ((Math.round(rot) % 360) + 360) % 360;
  if (normalized === 90 || normalized === 180 || normalized === 270) {
    return normalized;
  }
  return 0;
}

function fitWithinEdge(width: number, height: number, maxEdge: number): { width: number; height: number } {
  const safeW = Math.max(2, Math.round(width));
  const safeH = Math.max(2, Math.round(height));
  const longSide = Math.max(safeW, safeH);
  if (longSide <= maxEdge) {
    return { width: safeW, height: safeH };
  }
  const scale = maxEdge / longSide;
  return {
    width: Math.max(2, Math.round(safeW * scale)),
    height: Math.max(2, Math.round(safeH * scale)),
  };
}

function createCanvas2d(
  width: number,
  height: number,
): {
  canvas: HTMLCanvasElement | OffscreenCanvas;
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
} {
  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      return { canvas, ctx };
    }
  }
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      return { canvas, ctx };
    }
  }
  throw new AppError('ERR_EXPORT_ENCODE_FAILED', {
    userMessage: 'Canvas 2D コンテキストを初期化できませんでした。',
  });
}

function canvasToThumbnailDataUrl(
  source: HTMLCanvasElement | OffscreenCanvas,
  maxEdge = THUMB_MAX_EDGE_PX,
): string {
  if (typeof document === 'undefined') {
    return '';
  }
  const { width, height } = fitWithinEdge(source.width, source.height, maxEdge);
  const thumb = document.createElement('canvas');
  thumb.width = width;
  thumb.height = height;
  const ctx = thumb.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(source as CanvasImageSource, 0, 0, width, height);
  try {
    return thumb.toDataURL('image/jpeg', 0.72);
  } catch {
    return '';
  }
}

async function createVideoElementForFile(file: File): Promise<{
  video: HTMLVideoElement;
  cleanup: () => void;
}> {
  if (typeof document === 'undefined' || typeof URL === 'undefined') {
    throw new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT');
  }
  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = objectUrl;

  const cleanup = () => {
    try {
      video.pause();
      video.removeAttribute('src');
      video.load();
    } catch {
      // Ignore cleanup errors
    }
    URL.revokeObjectURL(objectUrl);
  };

  try {
    await new Promise<void>((resolve, reject) => {
      const timeoutId = setTimeout(() => {
        reject(new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT'));
      }, 15_000);

      const onLoaded = () => {
        clearTimeout(timeoutId);
        resolve();
      };
      const onError = () => {
        clearTimeout(timeoutId);
        reject(new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT'));
      };
      video.addEventListener('loadedmetadata', onLoaded, { once: true });
      video.addEventListener('error', onError, { once: true });
    });
    return { video, cleanup };
  } catch (err) {
    cleanup();
    throw err;
  }
}

async function seekVideoElement(video: HTMLVideoElement, timeSec: number): Promise<void> {
  const clamped = Math.max(0, Math.min(Number.isFinite(video.duration) ? video.duration : timeSec, timeSec));
  if (Math.abs(video.currentTime - clamped) < 0.005 && video.readyState >= 2) {
    return;
  }
  await new Promise<void>((resolve, reject) => {
    const timeoutId = setTimeout(() => {
      reject(new AppError('ERR_WORKER_TIMEOUT', { userMessage: '動画フレームのシークがタイムアウトしました。' }));
    }, 10_000);
    const onSeeked = () => {
      clearTimeout(timeoutId);
      resolve();
    };
    const onError = () => {
      clearTimeout(timeoutId);
      reject(new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT'));
    };
    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    video.currentTime = clamped;
  });
}

function createMediabunnyInput(file: File): Input<BlobSource> {
  return new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });
}

/**
 * Probes a video file's container, codec, dimensions, rotation, FPS, HDR, and audio track.
 * Uses Mediabunny demuxer first and falls back cleanly to `<video>` metadata for exotic containers.
 */
export async function probeVideoFile(file: File): Promise<VideoMetadataSummary> {
  const input = createMediabunnyInput(file);
  try {
    const inputFormat = await input.getFormat();
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      throw new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT', {
        userMessage: '映像トラックが含まれていないファイルです。',
      });
    }
    const audioTrack = await input.getPrimaryAudioTrack();

    let format: ContainerFormat = inferFormatFromFileName(file.name);
    if (inputFormat instanceof Mp4InputFormat) {
      format = 'mp4';
    } else if (inputFormat instanceof QuickTimeInputFormat) {
      format = 'mov';
    } else if (inputFormat instanceof WebMInputFormat) {
      format = 'webm';
    } else if (inputFormat instanceof MatroskaInputFormat) {
      format = 'mkv';
    }

    const [
      codedWidth,
      codedHeight,
      displayWidth,
      displayHeight,
      rawRotation,
      isHdr,
      videoCodecParam,
      videoCodecShort,
      metaDuration,
    ] = await Promise.all([
      videoTrack.getCodedWidth(),
      videoTrack.getCodedHeight(),
      videoTrack.getDisplayWidth(),
      videoTrack.getDisplayHeight(),
      videoTrack.getRotation(),
      videoTrack.hasHighDynamicRange().catch(() => false),
      videoTrack.getCodecParameterString().catch(() => null),
      videoTrack.getCodec().catch(() => null),
      videoTrack.getDurationFromMetadata().catch(() => null),
    ]);

    let durationSec = metaDuration ?? 0;
    if (!Number.isFinite(durationSec) || durationSec <= 0) {
      try {
        durationSec = await input.computeDuration([videoTrack]);
      } catch {
        durationSec = 0;
      }
    }

    let fpsEstimate = 30;
    try {
      const fpsMetrics = await videoTrack.computeFrameRateMetrics({ targetPacketCount: 128 });
      if (Number.isFinite(fpsMetrics.bestGuessFrameRate) && fpsMetrics.bestGuessFrameRate > 0) {
        fpsEstimate = Math.min(120, Math.max(1, fpsMetrics.bestGuessFrameRate));
      }
    } catch {
      fpsEstimate = 30;
    }

    let audioCodec: string | undefined;
    if (audioTrack) {
      const [audioParam, audioShort] = await Promise.all([
        audioTrack.getCodecParameterString().catch(() => null),
        audioTrack.getCodec().catch(() => null),
      ]);
      audioCodec = audioParam ?? audioShort ?? undefined;
    }

    const rotation = normalizeRotation(rawRotation);
    const safeDisplayW =
      displayWidth > 0 ? displayWidth : rotation % 180 === 90 ? codedHeight : codedWidth;
    const safeDisplayH =
      displayHeight > 0 ? displayHeight : rotation % 180 === 90 ? codedWidth : codedHeight;

    return {
      fileName: file.name,
      fileSize: file.size,
      format,
      durationSec: Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0,
      width: codedWidth,
      height: codedHeight,
      displayWidth: safeDisplayW,
      displayHeight: safeDisplayH,
      rotation,
      fpsEstimate,
      hasAudio: audioTrack !== null,
      audioCodec,
      videoCodec: videoCodecParam ?? videoCodecShort ?? undefined,
      isHdr,
    };
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    // Clean fallback to HTMLVideoElement for exotic containers (e.g. AVI)
    const { video, cleanup } = await createVideoElementForFile(file);
    try {
      const w = video.videoWidth;
      const h = video.videoHeight;
      const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      if (w <= 0 || h <= 0) {
        throw new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT');
      }
      return {
        fileName: file.name,
        fileSize: file.size,
        format: inferFormatFromFileName(file.name),
        durationSec: dur,
        width: w,
        height: h,
        displayWidth: w,
        displayHeight: h,
        rotation: 0,
        fpsEstimate: 30,
        hasAudio: true,
        isHdr: false,
      };
    } finally {
      cleanup();
    }
  } finally {
    input.dispose();
  }
}

function computeFilmstripTimestamps(durationSec: number, sampleCount: number): number[] {
  const effectiveDuration = Math.max(0.1, Math.min(durationSec, MEDIA_LIMITS.MAX_DURATION_SEC));
  const count = Math.max(1, Math.min(32, Math.round(sampleCount)));
  if (count === 1) {
    return [effectiveDuration * 0.5];
  }
  const start = effectiveDuration * 0.05;
  const end = effectiveDuration * 0.95;
  const timestamps: number[] = [];
  for (let i = 0; i < count; i++) {
    const t = start + ((end - start) * i) / (count - 1);
    timestamps.push(Number(t.toFixed(3)));
  }
  return timestamps;
}

/**
 * Extracts `sampleCount` (default 16) evenly spaced filmstrip frames across 5%..95% of duration
 * (clamped to <= 300s), runs `detector.detect()`, and returns thumbnails + detections.
 */
export async function extractFilmstripSamples(
  file: File,
  meta: VideoMetadataSummary,
  detector: HeadDetectorBackend,
  sampleCount = 16,
  onProgress?: (pct: number) => void,
): Promise<FilmstripSample[]> {
  const timestamps = computeFilmstripTimestamps(meta.durationSec, sampleCount);
  const { width: analysisW, height: analysisH } = fitWithinEdge(
    meta.displayWidth,
    meta.displayHeight,
    ANALYSIS_MAX_EDGE_PX,
  );

  const samples: FilmstripSample[] = [];
  const input = createMediabunnyInput(file);

  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack || !(await videoTrack.canDecode())) {
      throw new Error('Mediabunny video track cannot be decoded via WebCodecs');
    }

    const sink = new CanvasSink(videoTrack, {
      width: analysisW,
      height: analysisH,
      fit: 'fill',
      poolSize: 2,
    });

    const { canvas: readCanvas, ctx: readCtx } = createCanvas2d(analysisW, analysisH);
    let idx = 0;

    for await (const wrapped of sink.canvasesAtTimestamps(timestamps)) {
      const targetTime = timestamps[idx] ?? wrapped?.timestamp ?? 0;
      if (wrapped) {
        readCtx.drawImage(wrapped.canvas as CanvasImageSource, 0, 0, analysisW, analysisH);
        const imgData = readCtx.getImageData(0, 0, analysisW, analysisH);
        const detections = await detector.detect(
          { rgba: imgData.data, width: analysisW, height: analysisH },
          { computeColorHistograms: false },
        );
        const maxHeadRatio = detections.reduce((acc, d) => Math.max(acc, d.x2 - d.x1), 0);
        const thumbnailUrl = canvasToThumbnailDataUrl(readCanvas, THUMB_MAX_EDGE_PX);

        samples.push({
          timeSec: targetTime,
          thumbnailUrl,
          headCount: detections.length,
          maxHeadRatio,
          detections,
        });
      }
      idx++;
      onProgress?.(Math.min(100, Math.round((idx / timestamps.length) * 100)));
    }

    if (samples.length > 0) {
      return samples;
    }
  } catch {
    // Fall through to <video> element seek fallback
  } finally {
    input.dispose();
  }

  // Fallback: <video> element seeking
  const { video, cleanup } = await createVideoElementForFile(file);
  try {
    const { canvas, ctx } = createCanvas2d(analysisW, analysisH);
    for (let i = 0; i < timestamps.length; i++) {
      const targetTime = timestamps[i] ?? 0;
      await seekVideoElement(video, targetTime);
      ctx.drawImage(video, 0, 0, analysisW, analysisH);
      const imgData = ctx.getImageData(0, 0, analysisW, analysisH);
      const detections = await detector.detect(
        { rgba: imgData.data, width: analysisW, height: analysisH },
        { computeColorHistograms: false },
      );
      const maxHeadRatio = detections.reduce((acc, d) => Math.max(acc, d.x2 - d.x1), 0);
      const thumbnailUrl = canvasToThumbnailDataUrl(canvas, THUMB_MAX_EDGE_PX);

      samples.push({
        timeSec: targetTime,
        thumbnailUrl,
        headCount: detections.length,
        maxHeadRatio,
        detections,
      });
      onProgress?.(Math.min(100, Math.round(((i + 1) / timestamps.length) * 100)));
    }
    return samples;
  } finally {
    cleanup();
  }
}

/**
 * Extracts a single upright frame at `timeSec` and runs `detector.detect()` for Step 2 scene replacement.
 */
export async function extractFrameAtTime(
  file: File,
  meta: VideoMetadataSummary,
  timeSec: number,
  detector: HeadDetectorBackend,
  detectOptions?: { sensitivity?: SensitivityMode; enableSportsTiling?: boolean },
): Promise<{ imageBitmap: ImageBitmap; detections: Detection[] }> {
  const maxTime = Math.max(0, Math.min(meta.durationSec, MEDIA_LIMITS.MAX_DURATION_SEC) - 0.05);
  const clampedTime = Math.max(0, Math.min(maxTime, timeSec));

  const { width: previewW, height: previewH } = fitWithinEdge(
    meta.displayWidth,
    meta.displayHeight,
    PREVIEW_MAX_EDGE_PX,
  );
  const { width: analysisW, height: analysisH } = fitWithinEdge(
    meta.displayWidth,
    meta.displayHeight,
    ANALYSIS_MAX_EDGE_PX,
  );

  const forwardDetectOptions = {
    sensitivity: detectOptions?.sensitivity,
    enableSportsTiling: detectOptions?.enableSportsTiling,
    computeColorHistograms: false,
  };

  const input = createMediabunnyInput(file);
  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (videoTrack && (await videoTrack.canDecode())) {
      const sink = new CanvasSink(videoTrack, {
        width: previewW,
        height: previewH,
        fit: 'fill',
      });
      const wrapped = await sink.getCanvas(clampedTime);
      if (wrapped) {
        const { ctx: analysisCtx } = createCanvas2d(analysisW, analysisH);
        analysisCtx.drawImage(wrapped.canvas as CanvasImageSource, 0, 0, analysisW, analysisH);
        const imgData = analysisCtx.getImageData(0, 0, analysisW, analysisH);
        const detections = await detector.detect(
          { rgba: imgData.data, width: analysisW, height: analysisH },
          forwardDetectOptions,
        );
        const imageBitmap = await createImageBitmap(wrapped.canvas as CanvasImageSource);
        return { imageBitmap, detections };
      }
    }
  } catch {
    // Fall through to <video> seek fallback
  } finally {
    input.dispose();
  }

  const { video, cleanup } = await createVideoElementForFile(file);
  try {
    await seekVideoElement(video, clampedTime);
    const { canvas: previewCanvas, ctx: previewCtx } = createCanvas2d(previewW, previewH);
    previewCtx.drawImage(video, 0, 0, previewW, previewH);

    const { ctx: analysisCtx } = createCanvas2d(analysisW, analysisH);
    analysisCtx.drawImage(previewCanvas as CanvasImageSource, 0, 0, analysisW, analysisH);
    const imgData = analysisCtx.getImageData(0, 0, analysisW, analysisH);
    const detections = await detector.detect(
      { rgba: imgData.data, width: analysisW, height: analysisH },
      forwardDetectOptions,
    );
    const imageBitmap = await createImageBitmap(previewCanvas as CanvasImageSource);
    return { imageBitmap, detections };
  } finally {
    cleanup();
  }
}

type AudioPlan =
  | { mode: 'none' }
  | { mode: 'stripped' }
  | { mode: 'passthrough'; track: InputAudioTrack }
  | { mode: 'transcoded_aac'; track: InputAudioTrack; sampleRate: number; numberOfChannels: number };

async function resolveAudioPlan(
  audioTrack: InputAudioTrack | null,
  settings: MosaicSettings,
  capabilities: CapabilityReport,
): Promise<AudioPlan> {
  if (!audioTrack) {
    return { mode: 'none' };
  }
  if (!settings.keepAudio) {
    return { mode: 'stripped' };
  }

  const codec = await audioTrack.getCodec().catch(() => null);
  if (codec === 'aac') {
    return { mode: 'passthrough', track: audioTrack };
  }

  // Non-AAC audio: require WebCodecs AAC encoding; NEVER silently drop audio!
  const sampleRate = await audioTrack.getSampleRate().catch(() => 48_000);
  const numberOfChannels = await audioTrack.getNumberOfChannels().catch(() => 2);
  const canDecodeAudio = await audioTrack.canDecode().catch(() => false);
  const aacConfig = capabilities.webCodecsAudioAacSupported
    ? await selectAacEncoderConfig(sampleRate, numberOfChannels)
    : null;

  if (!canDecodeAudio || !aacConfig) {
    throw new AppError('ERR_AUDIO_TRANSCODE_UNAVAILABLE');
  }

  return {
    mode: 'transcoded_aac',
    track: audioTrack,
    sampleRate: aacConfig.sampleRate,
    numberOfChannels: aacConfig.numberOfChannels,
  };
}

/**
 * Reuses Pass 1 analysis cache whenever detection inputs match.
 * Note: track confirmation thresholds (`minTrackHits`, `minTrackMeanConf`,
 * `strongTrackPeakConf`), `reviewTracksBeforeExport`, mosaic appearance sliders,
 * and `manualOverrides` do NOT invalidate `pass1Cache`, allowing instant Pass 2 re-export.
 */
function canReusePass1Cache(
  cache: Pass1AnalysisCache | null | undefined,
  file: File,
  settings: MosaicSettings,
): cache is Pass1AnalysisCache {
  if (!cache) return false;
  return (
    cache.fileKey === buildFileKey(file) &&
    cache.sensitivity === settings.sensitivity &&
    cache.enableSportsTiling === settings.enableSportsTiling &&
    cache.trimToMaxDuration === settings.trimToMaxDuration &&
    cache.frameRecords.length > 0
  );
}

function clampUnit(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function cropTrackPeakThumbnailDataUrl(
  frameCanvas: HTMLCanvasElement | OffscreenCanvas,
  summary: TrackSummary,
): string {
  if (typeof document === 'undefined') {
    return '';
  }
  const fw = frameCanvas.width;
  const fh = frameCanvas.height;
  if (fw <= 0 || fh <= 0) {
    return '';
  }

  const x1 = clampUnit(Math.min(summary.peakBox.x1, summary.peakBox.x2)) * fw;
  const y1 = clampUnit(Math.min(summary.peakBox.y1, summary.peakBox.y2)) * fh;
  const x2 = clampUnit(Math.max(summary.peakBox.x1, summary.peakBox.x2)) * fw;
  const y2 = clampUnit(Math.max(summary.peakBox.y1, summary.peakBox.y2)) * fh;

  const bw = Math.max(4, x2 - x1);
  const bh = Math.max(4, y2 - y1);
  const cx = (x1 + x2) * 0.5;
  const cy = (y1 + y2) * 0.5;

  // Compute a padded ~2.2x 4:3/square crop around the detected target, clamped to frame bounds
  const minContext = Math.min(fw, fh) * 0.14;
  const padW = Math.max(bw * 2.2, bh * 2.2 * (4 / 3), minContext * (4 / 3));
  const cropW = Math.min(fw, padW);
  const padH = Math.max(bh * 2.2, cropW * (3 / 4), minContext);
  const cropH = Math.min(fh, padH);

  const sx = Math.max(0, Math.min(fw - cropW, cx - cropW * 0.5));
  const sy = Math.max(0, Math.min(fh - cropH, cy - cropH * 0.5));

  const scale = Math.min(1, TRACK_REVIEW_CROP_MAX_EDGE_PX / Math.max(cropW, cropH));
  const outW = Math.max(24, Math.round(cropW * scale));
  const outH = Math.max(24, Math.round(cropH * scale));

  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = outW;
  thumbCanvas.height = outH;
  const ctx = thumbCanvas.getContext('2d');
  if (!ctx) {
    return '';
  }

  ctx.drawImage(frameCanvas as CanvasImageSource, sx, sy, cropW, cropH, 0, 0, outW, outH);

  // Draw crisp thin amber (suspicious) or blue (confirmed) highlight box around the detected target
  const rx = ((x1 - sx) / cropW) * outW;
  const ry = ((y1 - sy) / cropH) * outH;
  const rw = Math.max(2, (bw / cropW) * outW);
  const rh = Math.max(2, (bh / cropH) * outH);

  ctx.save();
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.72)';
  ctx.lineWidth = 4;
  ctx.strokeRect(rx, ry, rw, rh);
  ctx.strokeStyle = summary.suspicious ? '#f59e0b' : '#38bdf8';
  ctx.lineWidth = 2;
  ctx.strokeRect(rx, ry, rw, rh);
  ctx.restore();

  try {
    return thumbCanvas.toDataURL('image/jpeg', 0.78);
  } catch {
    return '';
  }
}

/**
 * Decodes each track's peak-confidence frame in a single monotonic pass (up to 32 tracks),
 * crops a ~2.2x padded thumbnail with highlight box, and attaches `thumbnailDataUrl`.
 */
async function attachTrackPeakThumbnails(
  file: File,
  meta: VideoMetadataSummary,
  summaries: TrackSummary[],
  signal?: AbortSignal,
): Promise<void> {
  if (typeof document === 'undefined' || summaries.length === 0) {
    return;
  }

  const targets = summaries.slice(0, TRACK_REVIEW_THUMB_MAX_COUNT);
  const maxTime = Math.max(0, Math.min(meta.durationSec, MEDIA_LIMITS.MAX_DURATION_SEC) - 0.05);

  // Group targets by unique quantized timestamp so each video packet is decoded at most once
  const byTimestamp = new Map<number, TrackSummary[]>();
  for (const summary of targets) {
    const clamped = Math.max(0, Math.min(maxTime, summary.peakTimeSec));
    const key = Number(clamped.toFixed(3));
    const list = byTimestamp.get(key);
    if (list) {
      list.push(summary);
    } else {
      byTimestamp.set(key, [summary]);
    }
  }

  const uniqueTimes = Array.from(byTimestamp.keys()).sort((a, b) => a - b);
  if (uniqueTimes.length === 0) {
    return;
  }

  const { width: decodeW, height: decodeH } = fitWithinEdge(
    meta.displayWidth,
    meta.displayHeight,
    TRACK_REVIEW_DECODE_MAX_EDGE_PX,
  );

  // Primary path: Mediabunny CanvasSink monotonic batch decode
  const input = createMediabunnyInput(file);
  let attachedCount = 0;
  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (videoTrack && (await videoTrack.canDecode())) {
      const sink = new CanvasSink(videoTrack, {
        width: decodeW,
        height: decodeH,
        fit: 'fill',
        poolSize: 2,
      });

      let idx = 0;
      for await (const wrapped of sink.canvasesAtTimestamps(uniqueTimes)) {
        throwIfAborted(signal);
        const ts = uniqueTimes[idx];
        idx++;
        if (!wrapped || ts === undefined) continue;
        const group = byTimestamp.get(ts);
        if (!group) continue;

        for (const summary of group) {
          const dataUrl = cropTrackPeakThumbnailDataUrl(wrapped.canvas, summary);
          if (dataUrl) {
            summary.thumbnailDataUrl = dataUrl;
            attachedCount++;
          }
        }
      }
      if (attachedCount > 0) {
        return;
      }
    }
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    // Fall through to <video> seek fallback
  } finally {
    input.dispose();
  }

  // Fallback path: HTMLVideoElement seeking
  const { video, cleanup } = await createVideoElementForFile(file);
  try {
    const { canvas, ctx } = createCanvas2d(decodeW, decodeH);
    for (const ts of uniqueTimes) {
      throwIfAborted(signal);
      const group = byTimestamp.get(ts);
      if (!group) continue;
      await seekVideoElement(video, ts);
      ctx.drawImage(video, 0, 0, decodeW, decodeH);
      for (const summary of group) {
        const dataUrl = cropTrackPeakThumbnailDataUrl(canvas, summary);
        if (dataUrl) {
          summary.thumbnailDataUrl = dataUrl;
        }
      }
    }
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    // Best-effort thumbnail generation: review modal still functions without thumbnails
  } finally {
    cleanup();
  }
}

interface Pass1ExecutionResult {
  cache: Pass1AnalysisCache;
  videoTier: VideoEngineTier;
}

async function runPass1StreamingAnalysis(
  params: PipelineRunParams,
  maxEndTimeSec: number,
  totalSegments: number,
  estimatedTotalFrames: number,
  inferenceTier: ExecutionProviderTier,
): Promise<Pass1ExecutionResult> {
  const { file, meta, settings, detector, signal, onProgress, onCheckpoint } = params;
  const { width: analysisW, height: analysisH } = fitWithinEdge(
    meta.displayWidth,
    meta.displayHeight,
    ANALYSIS_MAX_EDGE_PX,
  );
  const { ctx: analysisCtx } = createCanvas2d(analysisW, analysisH);

  const tracker = new ByteTrackTracker({ sensitivity: settings.sensitivity });
  const frameRecords: FrameAnalysisRecord[] = [];

  let prevLuma: Uint8Array | null = null;
  let prevHist: Float32Array | null = null;
  let prevMinHeadWidthRatio: number | undefined;
  let frameIndex = 0;
  let lastCheckpointSegment = 0;
  const startWallMs = performance.now();

  const processAnalysisFrame = async (
    ptsUs: number,
    durationUs: number,
    videoTier: VideoEngineTier,
  ): Promise<'continue' | 'stop_trim'> => {
    throwIfAborted(signal);

    const ptsSec = ptsUs / 1e6;
    if (ptsSec > MEDIA_LIMITS.MAX_DECODED_PTS_SEC) {
      if (settings.trimToMaxDuration) {
        return 'stop_trim';
      }
      throw new AppError('ERR_MEDIA_DURATION_EXCEEDED');
    }
    if (frameIndex >= MEDIA_LIMITS.MAX_VIDEO_FRAMES) {
      if (settings.trimToMaxDuration) {
        return 'stop_trim';
      }
      throw new AppError('ERR_MEDIA_DURATION_EXCEEDED');
    }

    const imgData = analysisCtx.getImageData(0, 0, analysisW, analysisH);
    const rgba = imgData.data;

    const currLuma = downsampleToLuma160x90(rgba, analysisW, analysisH);
    const currHist = computeColorHistogram16(rgba, analysisW, analysisH);

    const detections = await detector.detect(
      { rgba, width: analysisW, height: analysisH },
      {
        sensitivity: settings.sensitivity,
        enableSportsTiling: settings.enableSportsTiling,
        prevMinHeadWidthRatio,
        computeColorHistograms: true,
      },
    );

    if (detections.length > 0) {
      let minRatio = 1;
      for (let i = 0; i < detections.length; i++) {
        const d = detections[i];
        if (!d) continue;
        const w = d.x2 - d.x1;
        if (w > 0 && w < minRatio) minRatio = w;
      }
      prevMinHeadWidthRatio = minRatio;
    } else {
      prevMinHeadWidthRatio = undefined;
    }

    const cameraAffine =
      prevLuma && prevHist
        ? estimateCameraMotionAndSceneCut(
            prevLuma,
            currLuma,
            prevHist,
            currHist,
            CMC_LUMA_WIDTH,
            CMC_LUMA_HEIGHT,
            detections,
          )
        : {
            matrix: new Float32Array([1, 0, 0, 0, 1, 0]),
            inlierRatio: 1,
            isSceneCut: false,
          };

    prevLuma = currLuma;
    prevHist = currHist;

    tracker.update(frameIndex, ptsUs, detections, cameraAffine);

    frameRecords.push({
      frameIndex,
      ptsUs,
      durationUs,
      sceneId: tracker.getSceneId(),
      isSceneCut: cameraAffine.isSceneCut,
      cameraAffine: Array.from(cameraAffine.matrix),
      detections: detections.map((d) => ({
        x1: d.x1,
        y1: d.y1,
        x2: d.x2,
        y2: d.y2,
        conf: d.conf,
        source: d.source,
      })),
    });

    frameIndex++;

    // 15-second segment checkpoint
    const completedSegments = Math.min(
      totalSegments,
      Math.floor(Math.max(0, ptsSec) / CHECKPOINT_CONFIG.SEGMENT_DURATION_SEC),
    );
    if (completedSegments > lastCheckpointSegment) {
      lastCheckpointSegment = completedSegments;
      onCheckpoint?.({
        stage: 'pass1',
        completedSec: ptsSec,
        completedSegments,
        totalSegments,
      });
    }

    // Progress & ETA reporting
    if (frameIndex === 1 || frameIndex % 4 === 0) {
      const elapsedSec = Math.max(0.001, (performance.now() - startWallMs) / 1000);
      const fps = frameIndex / elapsedSec;
      const denomFrames = Math.max(estimatedTotalFrames, frameIndex);
      const stagePct = Math.min(
        99,
        Math.round(
          Math.max(
            (ptsSec / Math.max(0.1, maxEndTimeSec)) * 100,
            (frameIndex / Math.max(1, denomFrames)) * 100,
          ),
        ),
      );
      const remainingFrames = Math.max(0, denomFrames - frameIndex);
      const etaSec = fps > 0.1 ? remainingFrames / fps : null;

      onProgress?.({
        stage: 'pass1_analyze',
        overallPct: Math.round(stagePct * 0.45),
        stagePct,
        currentFrame: frameIndex,
        totalFrames: denomFrames,
        completedSegments,
        totalSegments,
        etaSec,
        fps,
        inferenceTier,
        videoTier,
        backgroundHidden: isDocumentHidden(),
        wakeLockActive: Boolean(params.wakeLockActive),
        statusNote: 'AIが全フレームの頭部・動きを解析しています…',
      });
    }

    return 'continue';
  };

  // Primary path: Mediabunny + WebCodecs streaming decode
  const input = createMediabunnyInput(file);
  let usedWebCodecs = false;

  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (videoTrack && (await videoTrack.canDecode())) {
      usedWebCodecs = true;
      const sink = new VideoSampleSink(videoTrack);
      const defaultDurUs = Math.round(1e6 / Math.max(1, meta.fpsEstimate));
      const endBound = settings.trimToMaxDuration ? maxEndTimeSec : undefined;
      let prevPtsUs = -1;

      for await (const sample of sink.samples(0, endBound)) {
        try {
          // Drop edit-list pre-roll video frames completely before presentation t=0
          if (sample.timestamp + sample.duration <= 0) {
            continue;
          }

          const rawPtsUs = Math.round(sample.microsecondTimestamp);
          const ptsUs = prevPtsUs < 0 ? Math.max(0, rawPtsUs) : Math.max(prevPtsUs + 1, rawPtsUs);
          prevPtsUs = ptsUs;

          const durationUs =
            sample.microsecondDuration > 0
              ? Math.round(sample.microsecondDuration)
              : defaultDurUs;

          // VideoSample.draw automatically applies rotation and flip metadata upright
          sample.draw(analysisCtx, 0, 0, analysisW, analysisH);

          const action = await processAnalysisFrame(ptsUs, durationUs, 'webcodecs-hw');
          if (action === 'stop_trim') {
            break;
          }
        } finally {
          sample.close();
        }
      }
    }
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    if (usedWebCodecs && frameIndex > 0) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER', { cause: err });
    }
    usedWebCodecs = false;
  } finally {
    input.dispose();
  }

  // Fallback path: HTMLVideoElement sequential stepping when WebCodecs decode is unavailable
  if (!usedWebCodecs) {
    const { video, cleanup } = await createVideoElementForFile(file);
    try {
      const fps = Math.max(1, Math.min(60, meta.fpsEstimate || 30));
      const stepSec = 1 / fps;
      const durationUs = Math.round(stepSec * 1e6);

      for (let t = 0; t < maxEndTimeSec; t += stepSec) {
        await seekVideoElement(video, t);
        analysisCtx.drawImage(video, 0, 0, analysisW, analysisH);
        const action = await processAnalysisFrame(
          Math.round(t * 1e6),
          durationUs,
          'video-element-fallback',
        );
        if (action === 'stop_trim') {
          break;
        }
      }
    } finally {
      cleanup();
    }
  }

  const tracklets = tracker.finalize();
  const lastRecord = frameRecords[frameRecords.length - 1];
  const effectiveDurationSec = lastRecord
    ? (lastRecord.ptsUs + lastRecord.durationUs) / 1e6
    : maxEndTimeSec;

  onCheckpoint?.({
    stage: 'pass1',
    completedSec: effectiveDurationSec,
    completedSegments: totalSegments,
    totalSegments,
  });

  return {
    cache: {
      fileKey: buildFileKey(file),
      sensitivity: settings.sensitivity,
      enableSportsTiling: settings.enableSportsTiling,
      trimToMaxDuration: settings.trimToMaxDuration,
      frameRecords,
      tracklets,
      totalFrames: frameRecords.length,
      effectiveDurationSec,
      fpsEstimate: meta.fpsEstimate,
    },
    videoTier: usedWebCodecs ? 'webcodecs-hw' : 'video-element-fallback',
  };
}

/**
 * Executes the complete 2-Pass streaming FaceMosaic pipeline:
 * 1. Pass 1: Streaming decode + AI detection + CMC optical flow + ByteTrack (skippable via `cachedPass1`)
 * 2. Pass 1.5: Global Bidirectional Post-Processing (scene-strict stitching, Hermite gap fill, pre/post-roll, One-Euro envelope clamp)
 * 3. Pass 2: Streaming decode -> GPU `IrreversibleMosaicRenderer` -> WebCodecs H.264 -> Clean Whitelist MP4 muxer (zero `udta`/`meta`, `creation_time = 0`, AAC passthrough or transcode)
 * 4. Post-Export Gate: `assertCleanMp4OrThrow(outputBuffer)` before returning MP4 `Blob`
 */
export async function runFullAutoMosaicPipeline(
  params: PipelineRunParams,
): Promise<PipelineResult> {
  const {
    file,
    meta,
    settings,
    detector,
    capabilities,
    manualOverrides = [],
    signal,
    onProgress,
    onCheckpoint,
  } = params;

  throwIfAborted(signal);

  const inferenceTier: ExecutionProviderTier = detector.getTier();
  const effectiveCapDurationSec = settings.trimToMaxDuration
    ? Math.min(meta.durationSec, MEDIA_LIMITS.MAX_DURATION_SEC)
    : meta.durationSec;

  if (!settings.trimToMaxDuration && meta.durationSec > MEDIA_LIMITS.MAX_DECODED_PTS_SEC) {
    throw new AppError('ERR_MEDIA_DURATION_EXCEEDED');
  }

  const totalSegments = Math.max(
    1,
    Math.ceil(Math.max(0.1, effectiveCapDurationSec) / CHECKPOINT_CONFIG.SEGMENT_DURATION_SEC),
  );
  const estimatedTotalFrames = Math.max(
    1,
    Math.round(effectiveCapDurationSec * Math.max(1, meta.fpsEstimate || 30)),
  );

  onProgress?.({
    stage: 'preparing',
    overallPct: 1,
    stagePct: 50,
    currentFrame: 0,
    totalFrames: estimatedTotalFrames,
    completedSegments: 0,
    totalSegments,
    etaSec: null,
    fps: 0,
    inferenceTier,
    videoTier: capabilities.webCodecsVideoSupported ? 'webcodecs-hw' : 'video-element-fallback',
    backgroundHidden: isDocumentHidden(),
    wakeLockActive: Boolean(params.wakeLockActive),
    statusNote: 'エンコーダと音声トラックの互換性を確認しています…',
  });

  // Fail-fast audio feasibility check before burning Pass 1 + Pass 2 compute
  const probeInput = createMediabunnyInput(file);
  let audioPlanModePreview: AudioPlan['mode'] = 'none';
  try {
    const audioTrack = await probeInput.getPrimaryAudioTrack();
    const audioPlan = await resolveAudioPlan(audioTrack, settings, capabilities);
    audioPlanModePreview = audioPlan.mode;
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    if (settings.keepAudio && meta.hasAudio) {
      throw new AppError('ERR_AUDIO_TRANSCODE_UNAVAILABLE', { cause: err });
    }
    audioPlanModePreview = settings.keepAudio ? 'none' : 'stripped';
  } finally {
    probeInput.dispose();
  }

  // Output dimensions + H.264 encoder config verification
  const { width: outWidth, height: outHeight } = computeOutputDimensions(
    meta.displayWidth,
    meta.displayHeight,
    settings.outputResolutionCap,
  );
  const encoderConfig = await selectH264EncoderConfig(outWidth, outHeight, meta.fpsEstimate || 30);
  const videoTier: VideoEngineTier =
    encoderConfig.hardwareAcceleration === 'prefer-hardware' ? 'webcodecs-hw' : 'webcodecs-sw';

  // ---------------- PASS 1 (or instant cache reuse) ----------------
  let pass1Cache: Pass1AnalysisCache;
  if (canReusePass1Cache(params.cachedPass1, file, settings)) {
    pass1Cache = params.cachedPass1;
    onProgress?.({
      stage: 'pass1_analyze',
      overallPct: 45,
      stagePct: 100,
      currentFrame: pass1Cache.totalFrames,
      totalFrames: pass1Cache.totalFrames,
      completedSegments: totalSegments,
      totalSegments,
      etaSec: null,
      fps: 0,
      inferenceTier,
      videoTier,
      backgroundHidden: isDocumentHidden(),
      wakeLockActive: Boolean(params.wakeLockActive),
      statusNote: '解析キャッシュを再利用しています…',
    });
  } else {
    const pass1Result = await runPass1StreamingAnalysis(
      params,
      effectiveCapDurationSec,
      totalSegments,
      estimatedTotalFrames,
      inferenceTier,
    );
    pass1Cache = pass1Result.cache;

    if (params.disposeDetectorAfterPass1) {
      await detector.dispose().catch(() => undefined);
    }
  }

  throwIfAborted(signal);

  // ---------------- PASS 1.5: TRACK CONFIRMATION, REVIEW & BIDIRECTIONAL POST ----------------
  onProgress?.({
    stage: 'bidirectional_track',
    overallPct: 48,
    stagePct: 40,
    currentFrame: pass1Cache.totalFrames,
    totalFrames: pass1Cache.totalFrames,
    completedSegments: totalSegments,
    totalSegments,
    etaSec: null,
    fps: 0,
    inferenceTier,
    videoTier,
    backgroundHidden: isDocumentHidden(),
    wakeLockActive: Boolean(params.wakeLockActive),
    statusNote: '前後フレームの軌跡補間と漏れ防止パディングを計算しています…',
  });

  const { confirmed } = stitchAndConfirmTracklets(pass1Cache.tracklets, {
    minTrackHits: settings.minTrackHits,
    minTrackMeanConf: settings.minTrackMeanConf,
    strongTrackPeakConf: settings.strongTrackPeakConf,
    manualOverrides,
  });

  let excludedTrackIds: Set<number> = new Set();

  if (params.onReviewTracks && settings.reviewTracksBeforeExport !== false && confirmed.length > 0) {
    onProgress?.({
      stage: 'bidirectional_track',
      overallPct: 49,
      stagePct: 75,
      currentFrame: pass1Cache.totalFrames,
      totalFrames: pass1Cache.totalFrames,
      completedSegments: totalSegments,
      totalSegments,
      etaSec: null,
      fps: 0,
      inferenceTier,
      videoTier,
      backgroundHidden: isDocumentHidden(),
      wakeLockActive: Boolean(params.wakeLockActive),
      statusNote: '検出対象の確認画面を準備しています…',
    });

    const summaries: TrackSummary[] = confirmed.map((tracklet: Tracklet) =>
      summarizeTracklet(tracklet),
    );
    summaries.sort((a: TrackSummary, b: TrackSummary) => {
      if (a.suspicious !== b.suspicious) {
        return a.suspicious ? -1 : 1;
      }
      return a.meanConf - b.meanConf;
    });

    await attachTrackPeakThumbnails(file, meta, summaries, signal);
    throwIfAborted(signal);

    const reviewResult = await params.onReviewTracks(summaries);
    if (reviewResult === null) {
      throw new AppError('ERR_CANCELLED', { recoverable: true });
    }
    excludedTrackIds = reviewResult;
  }

  throwIfAborted(signal);

  const timeline = extractTimelineFromRecords(pass1Cache.frameRecords);
  const postResult = runBidirectionalPostProcessing({
    tracklets: confirmed,
    prepared: true,
    excludedTrackIds,
    frameTimestampsUs: timeline.frameTimestampsUs,
    frameSceneIds: timeline.frameSceneIds,
    sceneCutFrames: timeline.sceneCutFrames,
    settings,
    manualOverrides,
  });

  const masksByFrame: Map<number, MosaicMaskItem[]> = postResult.masksByFrame;
  const uncertainMoments: UncertainMoment[] = postResult.uncertainMoments.map((u) => ({ ...u }));
  const uncertainByFrameIndex = new Map<number, UncertainMoment>();
  for (const moment of uncertainMoments) {
    uncertainByFrameIndex.set(moment.frameIndex, moment);
  }

  throwIfAborted(signal);

  // ---------------- PASS 2: STREAMING RENDER + H.264 ENCODE + CLEAN MP4 MUX ----------------
  const pass2Input = createMediabunnyInput(file);
  const renderer = new IrreversibleMosaicRenderer(outWidth, outHeight);
  let encoder: VideoEncoder | null = null;
  let output: Output<Mp4OutputFormat, BufferTarget> | null = null;
  let audioMode: PipelineResult['audioMode'] = audioPlanModePreview;

  try {
    let pass2VideoTrack: InputVideoTrack | null = null;
    let pass2AudioTrack: InputAudioTrack | null = null;
    let canDecodeVideoWithMediabunny = false;
    let mediabunnyDemuxError: unknown = null;

    try {
      pass2VideoTrack = await pass2Input.getPrimaryVideoTrack();
      pass2AudioTrack = await pass2Input.getPrimaryAudioTrack();
      canDecodeVideoWithMediabunny = Boolean(pass2VideoTrack && (await pass2VideoTrack.canDecode()));
    } catch (err) {
      mediabunnyDemuxError = err;
      canDecodeVideoWithMediabunny = false;
    }

    if (mediabunnyDemuxError && settings.keepAudio && meta.hasAudio) {
      throw new AppError('ERR_AUDIO_TRANSCODE_UNAVAILABLE', { cause: mediabunnyDemuxError });
    }

    const audioPlan = await resolveAudioPlan(pass2AudioTrack, settings, capabilities);
    audioMode = audioPlan.mode;

    const target = new BufferTarget();
    output = new Output({
      format: new Mp4OutputFormat({ fastStart: 'in-memory' }),
      target,
    });
    // PRIVACY GUARANTEE: zero mvhd/tkhd/mdhd creation & modification timestamps, zero udta/meta atoms!
    output.setMetadataTags({ creationTime: null });

    const videoPacketSource = new EncodedVideoPacketSource('avc');
    // Rotation is baked upright into encoded pixels -> rotation: 0, no track name (no trak/udta)
    output.addVideoTrack(videoPacketSource, { rotation: 0 });

    let audioPacketSource: EncodedAudioPacketSource | null = null;
    let audioSampleSource: AudioSampleSource | null = null;

    if (audioPlan.mode === 'passthrough') {
      audioPacketSource = new EncodedAudioPacketSource('aac');
      output.addAudioTrack(audioPacketSource);
    } else if (audioPlan.mode === 'transcoded_aac') {
      audioSampleSource = new AudioSampleSource({
        codec: 'aac',
        bitrate: 128_000,
      });
      output.addAudioTrack(audioSampleSource);
    }

    await output.start();

    // Serialize VideoEncoder output callbacks into Mediabunny EncodedVideoPacketSource
    let encodeError: Error | null = null;
    let muxChain: Promise<void> = Promise.resolve();
    const durationByPtsUs = new Map<number, number>();
    const defaultFrameDurSec = 1 / Math.max(1, meta.fpsEstimate || 30);

    encoder = new VideoEncoder({
      output: (chunk, chunkMeta) => {
        const rawPacket = EncodedPacket.fromEncodedChunk(chunk);
        const fallbackDurUs = durationByPtsUs.get(chunk.timestamp);
        durationByPtsUs.delete(chunk.timestamp);
        const safeTimestamp = Math.max(0, rawPacket.timestamp);
        const safeDuration =
          rawPacket.duration > 0
            ? rawPacket.duration
            : fallbackDurUs && fallbackDurUs > 0
              ? fallbackDurUs / 1e6
              : defaultFrameDurSec;
        const packet =
          rawPacket.timestamp === safeTimestamp && rawPacket.duration === safeDuration
            ? rawPacket
            : rawPacket.clone({
                timestamp: safeTimestamp,
                duration: safeDuration,
              });

        muxChain = muxChain
          .then(() => videoPacketSource.add(packet, chunkMeta))
          .catch((err: unknown) => {
            if (!encodeError) {
              encodeError = err instanceof Error ? err : new Error(String(err));
            }
          });
      },
      error: (err) => {
        if (!encodeError) {
          encodeError = err instanceof Error ? err : new Error(String(err));
        }
      },
    });

    encoder.configure(encoderConfig);

    const keyFrameIntervalUs = 2_000_000; // 2-second GOP for smooth scrubbing
    let lastKeyFramePtsUs = -keyFrameIntervalUs;
    let encodedFrameCount = 0;
    let lastPass2CheckpointSeg = 0;
    const pass2StartMs = performance.now();
    const totalPass2Frames = Math.max(1, pass1Cache.totalFrames);

    const encodeRenderedFrame = async (
      frameIdx: number,
      ptsUs: number,
      durationUs: number,
    ): Promise<void> => {
      throwIfAborted(signal);
      if (encodeError) {
        throw new AppError('ERR_EXPORT_ENCODE_FAILED', { cause: encodeError });
      }
      if (!encoder) return;

      // Capture lightweight thumbnail for pre-export human review of uncertain moments
      const uncertain = uncertainByFrameIndex.get(frameIdx);
      if (uncertain && !uncertain.thumbnailDataUrl) {
        uncertain.thumbnailDataUrl = canvasToThumbnailDataUrl(
          renderer.getCanvas(),
          THUMB_MAX_EDGE_PX,
        );
      }

      // Apply encoder backpressure to prevent unbounded VRAM / RAM growth
      while (encoder.encodeQueueSize >= MAX_ENCODER_QUEUE_SIZE) {
        throwIfAborted(signal);
        if (encodeError) {
          throw new AppError('ERR_EXPORT_ENCODE_FAILED', { cause: encodeError });
        }
        await sleepMs(4);
      }

      const safeDurationUs =
        durationUs > 0 ? Math.round(durationUs) : Math.round(defaultFrameDurSec * 1e6);
      durationByPtsUs.set(ptsUs, safeDurationUs);

      const isKeyFrame = encodedFrameCount === 0 || ptsUs - lastKeyFramePtsUs >= keyFrameIntervalUs;
      if (isKeyFrame) {
        lastKeyFramePtsUs = ptsUs;
      }

      const outFrame = new VideoFrame(renderer.getCanvas() as CanvasImageSource, {
        timestamp: ptsUs,
        duration: safeDurationUs,
      });
      try {
        encoder.encode(outFrame, { keyFrame: isKeyFrame });
      } finally {
        outFrame.close();
      }

      encodedFrameCount++;
      const ptsSec = ptsUs / 1e6;

      const completedSegments = Math.min(
        totalSegments,
        Math.floor(Math.max(0, ptsSec) / CHECKPOINT_CONFIG.SEGMENT_DURATION_SEC),
      );
      if (completedSegments > lastPass2CheckpointSeg) {
        lastPass2CheckpointSeg = completedSegments;
        onCheckpoint?.({
          stage: 'pass2',
          completedSec: ptsSec,
          completedSegments,
          totalSegments,
        });
      }

      if (encodedFrameCount === 1 || encodedFrameCount % 4 === 0) {
        const elapsedSec = Math.max(0.001, (performance.now() - pass2StartMs) / 1000);
        const fps = encodedFrameCount / elapsedSec;
        const stagePct = Math.min(
          99,
          Math.round((encodedFrameCount / Math.max(totalPass2Frames, encodedFrameCount)) * 100),
        );
        const remainingFrames = Math.max(0, totalPass2Frames - encodedFrameCount);
        const etaSec = fps > 0.1 ? remainingFrames / fps : null;

        onProgress?.({
          stage: 'pass2_render',
          overallPct: 50 + Math.round(stagePct * 0.42),
          stagePct,
          currentFrame: encodedFrameCount,
          totalFrames: totalPass2Frames,
          completedSegments,
          totalSegments,
          etaSec,
          fps,
          inferenceTier,
          videoTier,
          backgroundHidden: isDocumentHidden(),
          wakeLockActive: Boolean(params.wakeLockActive),
          statusNote: '不可逆モザイクを描画してMP4に書き出しています…',
        });
      }
    };

    if (canDecodeVideoWithMediabunny && pass2VideoTrack) {
      const sink = new VideoSampleSink(pass2VideoTrack);
      const endBound = settings.trimToMaxDuration ? effectiveCapDurationSec : undefined;
      let frameIdx = 0;
      let prevPtsUs = -1;

      for await (const sample of sink.samples(0, endBound)) {
        try {
          throwIfAborted(signal);

          // Drop edit-list pre-roll video frames completely before presentation t=0
          if (sample.timestamp + sample.duration <= 0) {
            continue;
          }

          const rawPtsUs = Math.round(sample.microsecondTimestamp);
          const ptsUs = prevPtsUs < 0 ? Math.max(0, rawPtsUs) : Math.max(prevPtsUs + 1, rawPtsUs);
          prevPtsUs = ptsUs;
          const ptsSec = ptsUs / 1e6;

          if (ptsSec > MEDIA_LIMITS.MAX_DECODED_PTS_SEC || frameIdx >= MEDIA_LIMITS.MAX_VIDEO_FRAMES) {
            if (settings.trimToMaxDuration) {
              break;
            }
            throw new AppError('ERR_MEDIA_DURATION_EXCEEDED');
          }

          const durationUs =
            sample.microsecondDuration > 0
              ? Math.round(sample.microsecondDuration)
              : Math.round(defaultFrameDurSec * 1e6);

          const masks = masksByFrame.get(frameIdx) ?? [];
          const videoFrame = sample.toVideoFrame();
          try {
            renderer.render(videoFrame, {
              masks,
              settings,
              rotation: normalizeRotation(sample.rotation),
              flip: Boolean(sample.flip),
              isHdr: meta.isHdr,
            });
          } finally {
            videoFrame.close();
          }

          await encodeRenderedFrame(frameIdx, ptsUs, durationUs);
          frameIdx++;
        } finally {
          sample.close();
        }
      }
    } else {
      // Fallback Pass 2 decode via <video> element stepping
      const { video, cleanup } = await createVideoElementForFile(file);
      try {
        const { canvas: tempCanvas, ctx: tempCtx } = createCanvas2d(outWidth, outHeight);
        for (let frameIdx = 0; frameIdx < pass1Cache.frameRecords.length; frameIdx++) {
          throwIfAborted(signal);
          const rec = pass1Cache.frameRecords[frameIdx];
          if (!rec) continue;
          await seekVideoElement(video, rec.ptsUs / 1e6);
          drawUprightTo2dContext(tempCtx, video, outWidth, outHeight, 0);

          const masks = masksByFrame.get(frameIdx) ?? [];
          renderer.render(tempCanvas, {
            masks,
            settings,
            rotation: 0,
            isHdr: false,
          });
          await encodeRenderedFrame(frameIdx, rec.ptsUs, rec.durationUs);
        }
      } finally {
        cleanup();
      }
    }

    // Flush and close VideoEncoder cleanly
    await encoder.flush();
    await muxChain;
    if (encodeError) {
      throw new AppError('ERR_EXPORT_ENCODE_FAILED', { cause: encodeError });
    }
    encoder.close();
    encoder = null;
    videoPacketSource.close();

    onCheckpoint?.({
      stage: 'pass2',
      completedSec: pass1Cache.effectiveDurationSec,
      completedSegments: totalSegments,
      totalSegments,
    });

    // ---------------- AUDIO MUXING (PASSTHROUGH OR TRANSCODE) ----------------
    onProgress?.({
      stage: 'muxing',
      overallPct: 94,
      stagePct: 50,
      currentFrame: encodedFrameCount,
      totalFrames: encodedFrameCount,
      completedSegments: totalSegments,
      totalSegments,
      etaSec: 2,
      fps: 0,
      inferenceTier,
      videoTier,
      backgroundHidden: isDocumentHidden(),
      wakeLockActive: Boolean(params.wakeLockActive),
      statusNote: '音声トラックとクリーンなMP4コンテナを結合しています…',
    });

    if (audioPlan.mode === 'passthrough' && audioPacketSource) {
      const audioSink = new EncodedPacketSink(audioPlan.track);
      const audioDecoderConfig = await audioPlan.track.getDecoderConfig().catch(() => null);
      let isFirstPacket = true;
      let prevAudioTs = -1;

      for await (const rawPacket of audioSink.packets()) {
        throwIfAborted(signal);
        // Skip edit-list pre-roll audio packets completely before t=0 (common on iPhone/Android AAC)
        if (rawPacket.timestamp + rawPacket.duration <= 0) {
          continue;
        }
        if (settings.trimToMaxDuration && rawPacket.timestamp >= effectiveCapDurationSec) {
          break;
        }
        if (rawPacket.timestamp > MEDIA_LIMITS.MAX_DECODED_PTS_SEC) {
          break;
        }

        const safeTs =
          prevAudioTs < 0
            ? Math.max(0, rawPacket.timestamp)
            : Math.max(prevAudioTs + 0.000001, rawPacket.timestamp);
        prevAudioTs = safeTs;
        const safeDur = rawPacket.duration > 0 ? rawPacket.duration : 1024 / 48_000;
        const packet =
          rawPacket.timestamp === safeTs && rawPacket.duration === safeDur
            ? rawPacket
            : rawPacket.clone({ timestamp: safeTs, duration: safeDur });

        if (isFirstPacket && audioDecoderConfig) {
          await audioPacketSource.add(packet, { decoderConfig: audioDecoderConfig });
          isFirstPacket = false;
        } else {
          await audioPacketSource.add(packet);
          isFirstPacket = false;
        }
      }
      audioPacketSource.close();
    } else if (audioPlan.mode === 'transcoded_aac' && audioSampleSource) {
      const audioSampleSink = new AudioSampleSink(audioPlan.track);
      const endBound = settings.trimToMaxDuration ? effectiveCapDurationSec : undefined;

      for await (const audioSample of audioSampleSink.samples(0, endBound)) {
        try {
          throwIfAborted(signal);
          if (audioSample.timestamp + audioSample.duration <= 0) {
            continue;
          }
          if (audioSample.timestamp > MEDIA_LIMITS.MAX_DECODED_PTS_SEC) {
            break;
          }
          await audioSampleSource.add(audioSample);
        } finally {
          audioSample.close();
        }
      }
      audioSampleSource.close();
    }

    await output.finalize();

    const outputBuffer = target.buffer;
    if (!outputBuffer || outputBuffer.byteLength < 64) {
      throw new AppError('ERR_EXPORT_ENCODE_FAILED', {
        userMessage: 'MP4ファイルの生成結果が空でした。設定を見直して再試行してください。',
      });
    }

    // ---------------- POST-EXPORT FAIL-CLOSED METADATA GATE ----------------
    onProgress?.({
      stage: 'verifying',
      overallPct: 98,
      stagePct: 90,
      currentFrame: encodedFrameCount,
      totalFrames: encodedFrameCount,
      completedSegments: totalSegments,
      totalSegments,
      etaSec: 0,
      fps: 0,
      inferenceTier,
      videoTier,
      backgroundHidden: isDocumentHidden(),
      wakeLockActive: Boolean(params.wakeLockActive),
      statusNote: 'メタデータ・GPS完全除去を最終検証しています…',
    });

    assertCleanMp4OrThrow(outputBuffer);

    onProgress?.({
      stage: 'verifying',
      overallPct: 100,
      stagePct: 100,
      currentFrame: encodedFrameCount,
      totalFrames: encodedFrameCount,
      completedSegments: totalSegments,
      totalSegments,
      etaSec: 0,
      fps: 0,
      inferenceTier,
      videoTier,
      backgroundHidden: isDocumentHidden(),
      wakeLockActive: Boolean(params.wakeLockActive),
      statusNote: '検証完了！安全に保存できます。',
    });

    return {
      outputBlob: new Blob([outputBuffer], { type: 'video/mp4' }),
      outputWidth: outWidth,
      outputHeight: outHeight,
      frameCount: encodedFrameCount,
      durationSec: pass1Cache.effectiveDurationSec,
      audioMode,
      uncertainMoments,
      pass1Cache,
      videoTier,
      inferenceTier,
    };
  } catch (err) {
    if (output && output.state === 'started') {
      await output.cancel().catch(() => undefined);
    }
    if (err instanceof AppError) {
      throw err;
    }
    throw new AppError('ERR_EXPORT_ENCODE_FAILED', { cause: err });
  } finally {
    if (encoder && encoder.state !== 'closed') {
      try {
        encoder.close();
      } catch {
        // Ignore close error on aborted encoder
      }
    }
    renderer.dispose();
    pass2Input.dispose();
  }
}
