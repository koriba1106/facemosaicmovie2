import { MEDIA_LIMITS } from '../config/constants';
import type { CapabilityReport, ExecutionProviderTier, OutputResolutionCap } from '../types/domain';
import { AppError } from '../types/errors';

interface GpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

interface GpuAdapterLike {
  readonly info?: GpuAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GpuAdapterInfoLike>;
}

interface GpuLike {
  requestAdapter: (options?: { powerPreference?: 'high-performance' | 'low-power' }) => Promise<GpuAdapterLike | null>;
}

interface NavigatorExtended extends Navigator {
  readonly gpu?: GpuLike;
  readonly deviceMemory?: number;
  readonly userAgentData?: {
    readonly mobile?: boolean;
  };
}

interface WebGpuProbeResult {
  supported: boolean;
  adapterName: string | null;
}

async function probeWebGpu(): Promise<WebGpuProbeResult> {
  if (typeof navigator === 'undefined') {
    return { supported: false, adapterName: null };
  }
  const nav = navigator as NavigatorExtended;
  if (!nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return { supported: false, adapterName: null };
  }
  try {
    let adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      adapter = await nav.gpu.requestAdapter();
    }
    if (!adapter) {
      return { supported: false, adapterName: null };
    }
    let info: GpuAdapterInfoLike | undefined = adapter.info;
    if (!info && typeof adapter.requestAdapterInfo === 'function') {
      try {
        info = await adapter.requestAdapterInfo();
      } catch {
        info = undefined;
      }
    }
    const nameParts = [info?.description, info?.device, info?.vendor, info?.architecture].filter(
      (part): part is string => typeof part === 'string' && part.trim().length > 0,
    );
    const adapterName = nameParts[0] ?? 'WebGPU Adapter';
    return { supported: true, adapterName };
  } catch {
    return { supported: false, adapterName: null };
  }
}

function probeWebGl2(): boolean {
  try {
    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(2, 2);
      const gl = canvas.getContext('webgl2');
      if (gl) {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return true;
      }
    }
  } catch {
    // Fall through to HTMLCanvasElement probe
  }

  try {
    if (typeof document !== 'undefined') {
      const canvas = document.createElement('canvas');
      canvas.width = 2;
      canvas.height = 2;
      const gl = canvas.getContext('webgl2');
      if (gl) {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return true;
      }
    }
  } catch {
    return false;
  }
  return false;
}

async function probeWebCodecsVideo(): Promise<boolean> {
  if (
    typeof VideoDecoder === 'undefined' ||
    typeof VideoEncoder === 'undefined' ||
    typeof VideoDecoder.isConfigSupported !== 'function' ||
    typeof VideoEncoder.isConfigSupported !== 'function'
  ) {
    return false;
  }

  const probeCodecs = ['avc1.640028', 'avc1.4D4028', 'avc1.42E028', 'avc1.42001E'] as const;

  let decodeSupported = false;
  for (const codec of probeCodecs) {
    try {
      const res = await VideoDecoder.isConfigSupported({
        codec,
        codedWidth: 640,
        codedHeight: 360,
      });
      if (res.supported) {
        decodeSupported = true;
        break;
      }
    } catch {
      // Try next profile
    }
  }
  if (!decodeSupported) {
    return false;
  }

  for (const codec of probeCodecs) {
    for (const hardwareAcceleration of ['prefer-hardware', 'no-preference'] as const) {
      try {
        const res = await VideoEncoder.isConfigSupported({
          codec,
          width: 640,
          height: 360,
          bitrate: 1_500_000,
          framerate: 30,
          hardwareAcceleration,
        });
        if (res.supported) {
          return true;
        }
      } catch {
        // Try next candidate
      }
    }
  }
  return false;
}

async function probeWebCodecsAudioAac(): Promise<boolean> {
  if (typeof AudioEncoder === 'undefined' || typeof AudioEncoder.isConfigSupported !== 'function') {
    return false;
  }
  try {
    const res = await AudioEncoder.isConfigSupported({
      codec: 'mp4a.40.2',
      sampleRate: 48000,
      numberOfChannels: 2,
      bitrate: 128000,
    });
    return Boolean(res.supported);
  } catch {
    return false;
  }
}

async function probeOpfs(): Promise<boolean> {
  if (typeof navigator === 'undefined' || typeof navigator.storage?.getDirectory !== 'function') {
    return false;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return Boolean(root);
  } catch {
    return false;
  }
}

function probeCanShareFiles(): boolean {
  if (typeof navigator === 'undefined' || typeof navigator.canShare !== 'function' || typeof File === 'undefined') {
    return false;
  }
  try {
    const dummyFile = new File([new Uint8Array(4)], 'probe.mp4', { type: 'video/mp4' });
    return navigator.canShare({ files: [dummyFile] });
  } catch {
    return false;
  }
}

function detectIsMobile(): boolean {
  if (typeof navigator === 'undefined') {
    return false;
  }
  const nav = navigator as NavigatorExtended;
  if (typeof nav.userAgentData?.mobile === 'boolean') {
    return nav.userAgentData.mobile;
  }
  const ua = nav.userAgent ?? '';
  if (/Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini|Mobile/i.test(ua)) {
    return true;
  }
  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    try {
      const coarse = window.matchMedia('(pointer: coarse)').matches;
      const narrow = window.matchMedia('(max-width: 900px)').matches;
      if (coarse && narrow) {
        return true;
      }
    } catch {
      // Ignore matchMedia failures
    }
  }
  return false;
}

function detectDeviceMemoryGb(isMobile: boolean): number {
  if (typeof navigator !== 'undefined') {
    const mem = (navigator as NavigatorExtended).deviceMemory;
    if (typeof mem === 'number' && Number.isFinite(mem) && mem > 0) {
      return mem;
    }
  }
  return isMobile ? 4 : 8;
}

function chooseRecommendedInferenceTier(webGpuSupported: boolean, crossOriginIsolated: boolean): ExecutionProviderTier {
  if (webGpuSupported) {
    return 'webgpu';
  }
  if (crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined') {
    return 'wasm-mt';
  }
  return 'wasm-st';
}

/**
 * Probes browser GPU, WebCodecs, storage, isolation, and device capabilities
 * using actual feature/config checks (not superficial property existence checks).
 */
export async function detectCapabilities(): Promise<CapabilityReport> {
  const [webGpu, webCodecsVideoSupported, webCodecsAudioAacSupported, opfsSupported] = await Promise.all([
    probeWebGpu(),
    probeWebCodecsVideo(),
    probeWebCodecsAudioAac(),
    probeOpfs(),
  ]);

  const webGl2Supported = probeWebGl2();
  const crossOriginIsolated = Boolean(
    typeof globalThis !== 'undefined' &&
      'crossOriginIsolated' in globalThis &&
      Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated),
  );
  const wakeLockSupported =
    typeof navigator !== 'undefined' &&
    'wakeLock' in navigator &&
    typeof (navigator as Navigator & { wakeLock?: { request?: unknown } }).wakeLock?.request === 'function';
  const webLocksSupported =
    typeof navigator !== 'undefined' &&
    'locks' in navigator &&
    typeof navigator.locks?.request === 'function';
  const canShareFiles = probeCanShareFiles();
  const isMobile = detectIsMobile();
  const deviceMemoryGb = detectDeviceMemoryGb(isMobile);
  const recommendedInferenceTier = chooseRecommendedInferenceTier(webGpu.supported, crossOriginIsolated);

  return {
    webGpuSupported: webGpu.supported,
    webGpuAdapterName: webGpu.adapterName,
    webGl2Supported,
    webCodecsVideoSupported,
    webCodecsAudioAacSupported,
    crossOriginIsolated,
    opfsSupported,
    wakeLockSupported,
    webLocksSupported,
    canShareFiles,
    isMobile,
    deviceMemoryGb,
    recommendedInferenceTier,
  };
}

/**
 * Computes aspect-ratio-preserving output dimensions for the requested cap,
 * without upscaling and guaranteeing even dimensions >= MEDIA_LIMITS.MIN_DIMENSION_PX (16).
 */
export function computeOutputDimensions(
  displayWidth: number,
  displayHeight: number,
  cap: OutputResolutionCap,
): { width: number; height: number } {
  const safeW = Number.isFinite(displayWidth) && displayWidth > 0 ? displayWidth : MEDIA_LIMITS.MIN_DIMENSION_PX;
  const safeH = Number.isFinite(displayHeight) && displayHeight > 0 ? displayHeight : MEDIA_LIMITS.MIN_DIMENSION_PX;

  let maxLong: number = MEDIA_LIMITS.MAX_DIMENSION_PX;
  let maxShort: number = MEDIA_LIMITS.MAX_DIMENSION_PX;

  if (cap === '1080p') {
    maxLong = 1920;
    maxShort = 1080;
  } else if (cap === '720p') {
    maxLong = 1280;
    maxShort = 720;
  }

  const longSide = Math.max(safeW, safeH);
  const shortSide = Math.min(safeW, safeH);

  let scale = Math.min(1, maxLong / longSide, maxShort / shortSide);

  // Also ensure total pixel count does not exceed MAX_FRAME_PIXELS
  const scaledPixels = safeW * scale * (safeH * scale);
  if (scaledPixels > MEDIA_LIMITS.MAX_FRAME_PIXELS) {
    scale *= Math.sqrt(MEDIA_LIMITS.MAX_FRAME_PIXELS / scaledPixels);
  }

  const rawW = Math.round(safeW * scale);
  const rawH = Math.round(safeH * scale);

  const evenW = Math.max(MEDIA_LIMITS.MIN_DIMENSION_PX, rawW & ~1);
  const evenH = Math.max(MEDIA_LIMITS.MIN_DIMENSION_PX, rawH & ~1);

  return { width: evenW, height: evenH };
}

function selectH264LevelHex(width: number, height: number, fps: number): string {
  const pixels = width * height;
  const pixelsPerSec = pixels * fps;

  if (pixels > 2_228_224 || pixelsPerSec > 133_693_440) {
    // 4K60 -> Level 5.2 (52 = 0x34), 4K30 -> Level 5.1 (51 = 0x33)
    return pixelsPerSec > 251_658_240 ? '34' : '33';
  }
  if (pixels > 921_600) {
    // 1080p60 -> Level 4.2 (42 = 0x2A), 1080p30 -> Level 4.0 (40 = 0x28)
    return fps > 32 ? '2A' : '28';
  }
  // 720p30 -> Level 3.1 (31 = 0x1F), 720p60 -> Level 3.2 (32 = 0x20)
  return fps > 32 ? '20' : '1F';
}

function estimateTargetVideoBitrate(width: number, height: number, fps: number): number {
  const pixels = width * height;
  const rawBitrate = pixels * fps * 0.14;
  return Math.round(Math.min(28_000_000, Math.max(1_500_000, rawBitrate)));
}

/**
 * Probes whether a VideoEncoderConfig actually succeeds at runtime (configure + 1 frame + flush),
 * catching Windows MediaFoundation / GPU driver quirks where isConfigSupported() returns true
 * but encode()/flush() fails at runtime.
 */
async function probeVideoEncoderRuntime(config: VideoEncoderConfig): Promise<boolean> {
  if (typeof VideoFrame === 'undefined') {
    return true;
  }
  let enc: VideoEncoder | null = null;
  let failed = false;
  let outputCount = 0;
  try {
    enc = new VideoEncoder({
      output: () => {
        outputCount++;
      },
      error: () => {
        failed = true;
      },
    });
    enc.configure(config);
    const frameBuf = new Uint8Array(config.width * config.height * 4);
    const probeFrame = new VideoFrame(frameBuf, {
      format: 'RGBA',
      codedWidth: config.width,
      codedHeight: config.height,
      timestamp: 0,
      duration: 33_333,
    });
    try {
      enc.encode(probeFrame, { keyFrame: true });
    } finally {
      probeFrame.close();
    }
    await enc.flush();
    return !failed && outputCount > 0;
  } catch {
    return false;
  } finally {
    if (enc) {
      try {
        enc.close();
      } catch {
        // ignore
      }
    }
  }
}

/**
 * Selects the best supported WebCodecs H.264 VideoEncoderConfig:
 * - Normalizes dimensions to even integers >= 16
 * - Orders profiles Main/High/Baseline at appropriate H.264 level (omitting quality B-frame reordering for stable MP4 muxing)
 * - Verifies runtime encode+flush so broken HW drivers automatically degrade to prefer-software
 */
export async function selectH264EncoderConfig(
  width: number,
  height: number,
  fps: number,
): Promise<VideoEncoderConfig> {
  if (typeof VideoEncoder === 'undefined' || typeof VideoEncoder.isConfigSupported !== 'function') {
    throw new AppError('ERR_EXPORT_ENCODE_FAILED', {
      userMessage: 'このブラウザは WebCodecs による動画エンコードに対応していません。',
    });
  }

  const evenWidth = Math.max(MEDIA_LIMITS.MIN_DIMENSION_PX, Math.floor(width) & ~1);
  const evenHeight = Math.max(MEDIA_LIMITS.MIN_DIMENSION_PX, Math.floor(height) & ~1);
  const safeFps = Number.isFinite(fps) && fps > 0 ? Math.min(120, Math.max(1, Math.round(fps))) : 30;

  const levelHex = selectH264LevelHex(evenWidth, evenHeight, safeFps);
  const bitrate = estimateTargetVideoBitrate(evenWidth, evenHeight, safeFps);

  const codecCandidates = Array.from(
    new Set<string>([
      `avc1.6400${levelHex}`, // High Profile
      `avc1.4D40${levelHex}`, // Main Profile
      `avc1.42E0${levelHex}`, // Constrained Baseline Profile
      'avc1.640028', // High L4.0
      'avc1.4D4028', // Main L4.0
      'avc1.42E028', // Baseline L4.0
      'avc1.42001E', // Baseline L3.0
    ]),
  );

  const hwModes: readonly HardwareAcceleration[] = [
    'prefer-hardware',
    'no-preference',
    'prefer-software',
  ];

  for (const hardwareAcceleration of hwModes) {
    for (const codec of codecCandidates) {
      // Avoid latencyMode: 'quality' to prevent MediaFoundation B-frame DTS/PTS reordering errors
      const candidate: VideoEncoderConfig = {
        codec,
        width: evenWidth,
        height: evenHeight,
        bitrate,
        framerate: safeFps,
        hardwareAcceleration,
        avc: { format: 'avc' },
      };

      try {
        const support = await VideoEncoder.isConfigSupported(candidate);
        if (support.supported) {
          const resolved: VideoEncoderConfig = {
            ...candidate,
            ...(support.config ?? {}),
            width: evenWidth,
            height: evenHeight,
            codec: support.config?.codec ?? codec,
            avc: { format: 'avc' },
          };
          if (await probeVideoEncoderRuntime(resolved)) {
            return resolved;
          }
        }
      } catch {
        // Try next candidate
      }
    }
  }

  throw new AppError('ERR_EXPORT_ENCODE_FAILED', {
    userMessage: 'このブラウザで互換性のある H.264 エンコーダ設定を見つけられませんでした。出力解像度を下げてお試しください。',
  });
}

/**
 * Selects a supported WebCodecs AAC-LC AudioEncoderConfig, or returns null
 * if the browser cannot encode AAC (e.g. Firefox or Safari < 26).
 */
export async function selectAacEncoderConfig(
  sampleRate: number,
  numberOfChannels: number,
  bitrate = 128_000,
): Promise<AudioEncoderConfig | null> {
  if (typeof AudioEncoder === 'undefined' || typeof AudioEncoder.isConfigSupported !== 'function') {
    return null;
  }

  const safeChannels = Math.min(2, Math.max(1, Math.round(numberOfChannels || 2)));
  const candidateRates = Array.from(
    new Set<number>([
      sampleRate === 44_100 || sampleRate === 48_000 ? sampleRate : 48_000,
      48_000,
      44_100,
    ]),
  );

  for (const sr of candidateRates) {
    const config: AudioEncoderConfig = {
      codec: 'mp4a.40.2',
      sampleRate: sr,
      numberOfChannels: safeChannels,
      bitrate,
    };
    try {
      const support = await AudioEncoder.isConfigSupported(config);
      if (support.supported) {
        return {
          ...config,
          ...(support.config ?? {}),
        };
      }
    } catch {
      // Try next sample rate
    }
  }
  return null;
}
