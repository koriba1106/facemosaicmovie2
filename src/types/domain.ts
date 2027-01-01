export type AppStep =
  | 'IDLE'
  | 'VALIDATING'
  | 'DURATION_GUARD'
  | 'EXTRACTING_SCENES'
  | 'TUNING'
  | 'PROCESSING'
  | 'REVIEW_UNCERTAIN'
  | 'COMPLETED';

export type ContainerFormat = 'mp4' | 'mov' | 'webm' | 'mkv' | 'avi';

export type MosaicStyle = 'irreversible_mosaic' | 'solid_mask';
export type MosaicSizingMode = 'adaptive' | 'fixed';
export type SensitivityMode = 'standard' | 'sports_high';
export type OutputResolutionCap = 'original' | '1080p' | '720p';

export interface MosaicSettings {
  /** Coverage scale percentage: 85..200 (default 135) */
  scalePct: number;
  /** Coarseness level: 1..10 (default 7) */
  coarseness: number;
  /** Adaptive head-relative or fixed px */
  sizingMode: MosaicSizingMode;
  /** Used when sizingMode === 'fixed' */
  fixedTilePx: number;
  /** Irreversible tile mosaic vs information-theoretic solid fill */
  style: MosaicStyle;
  /** Standard vs High-sensitivity sports/fast-motion tracking */
  sensitivity: SensitivityMode;
  /** Enable adaptive 2x2 ROI tiling for small/distant sports heads */
  enableSportsTiling: boolean;
  /** Keep audio (default true) or strip audio track completely */
  keepAudio: boolean;
  /** Optional downscale cap (e.g. 4K -> 1080p on mobile) */
  outputResolutionCap: OutputResolutionCap;
  /** Trim to first 300s if input > 5 min */
  trimToMaxDuration: boolean;
  /** Track confirmation gate: minimum hits before mosaicking a low-peak track (default 3) */
  minTrackHits?: number;
  /** Track confirmation gate: minimum mean confidence (default 0.40) */
  minTrackMeanConf?: number;
  /** Privacy-first peak confidence override: always keep tracks reaching this peak (default 0.85) */
  strongTrackPeakConf?: number;
  /** Show pre-export detected-track review modal between Pass 1 and Pass 2 (default true) */
  reviewTracksBeforeExport?: boolean;
}

export type PrivacyLevel = 'high' | 'standard' | 'low';

export interface PrivacyAssessment {
  level: PrivacyLevel;
  worstBlocksAcrossHead: number;
  effectiveTilePxMin: number;
  reason: string;
}

/** Normalized [0..1] bounding box in upright (rotation-corrected) frame space */
export interface NormalizedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export type DetectionSource = 'head' | 'face' | 'body_prior' | 'manual';

export interface Detection extends NormalizedBox {
  conf: number;
  source: DetectionSource;
  /** Optional 16-bin normalized HSV color histogram for tracklet re-linking */
  colorHist?: Float32Array;
}

export interface CameraAffine {
  /** 2x3 affine matrix [a, b, tx, c, d, ty] mapping prev normalized coords -> curr normalized coords */
  matrix: Float32Array;
  inlierRatio: number;
  isSceneCut: boolean;
}

export interface TrackObservation {
  frameIndex: number;
  ptsUs: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
  conf: number;
  source: 'detected' | 'body_prior' | 'interpolated' | 'padded' | 'manual';
}

export interface Tracklet {
  id: number;
  sceneId: number;
  observations: TrackObservation[];
  avgColorHist?: Float32Array;
}

export interface TrackSummary {
  trackId: number;
  startSec: number;
  endSec: number;
  hits: number;
  meanConf: number;
  peakConf: number;
  peakTimeSec: number;
  peakBox: NormalizedBox;
  flags: string[];
  suspicious: boolean;
  thumbnailDataUrl?: string;
}

export interface MosaicMaskItem {
  /** Center and radii in normalized [0..1] coordinates */
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  /** Head width in normalized [0..1] before scale expansion (for adaptive coarseness) */
  baseHeadW: number;
  trackId: number;
  source: TrackObservation['source'];
  conf: number;
}

export interface ManualOverride {
  id: string;
  action: 'add' | 'exclude';
  /** Inclusive time window in seconds */
  startSec: number;
  endSec: number;
  box: NormalizedBox;
  /** When true on an 'exclude' override, excludes any track overlapping this box across its entire lifetime */
  followTrack?: boolean;
}

export interface UncertainMoment {
  frameIndex: number;
  timeSec: number;
  reason: 'low_confidence' | 'scene_cut' | 'body_prior_only';
  boxes: NormalizedBox[];
  thumbnailDataUrl?: string;
}

export interface FrameAnalysisRecord {
  frameIndex: number;
  ptsUs: number;
  durationUs: number;
  sceneId: number;
  isSceneCut: boolean;
  cameraAffine: number[];
  detections: Array<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    conf: number;
    source: DetectionSource;
  }>;
}

export interface VideoMetadataSummary {
  fileName: string;
  fileSize: number;
  format: ContainerFormat;
  durationSec: number;
  width: number;
  height: number;
  /** Upright dimensions after rotation metadata */
  displayWidth: number;
  displayHeight: number;
  rotation: 0 | 90 | 180 | 270;
  fpsEstimate: number;
  hasAudio: boolean;
  audioCodec?: string;
  videoCodec?: string;
  isHdr: boolean;
}

export interface ExtractedScene {
  slot: 1 | 2;
  label: string;
  timeSec: number;
  width: number;
  height: number;
  imageBitmap: ImageBitmap;
  detections: Detection[];
}

export interface FilmstripSample {
  timeSec: number;
  thumbnailUrl: string;
  headCount: number;
  maxHeadRatio: number;
  detections: Detection[];
}

export type ExecutionProviderTier = 'webgpu' | 'wasm-mt' | 'wasm-st';
export type VideoEngineTier = 'webcodecs-hw' | 'webcodecs-sw' | 'video-element-fallback';

export interface CapabilityReport {
  webGpuSupported: boolean;
  webGpuAdapterName: string | null;
  webGl2Supported: boolean;
  webCodecsVideoSupported: boolean;
  webCodecsAudioAacSupported: boolean;
  crossOriginIsolated: boolean;
  opfsSupported: boolean;
  wakeLockSupported: boolean;
  webLocksSupported: boolean;
  canShareFiles: boolean;
  isMobile: boolean;
  deviceMemoryGb: number;
  recommendedInferenceTier: ExecutionProviderTier;
}

export interface ProcessingProgress {
  stage: 'preparing' | 'pass1_analyze' | 'bidirectional_track' | 'pass2_render' | 'muxing' | 'verifying';
  overallPct: number;
  stagePct: number;
  currentFrame: number;
  totalFrames: number;
  completedSegments: number;
  totalSegments: number;
  etaSec: number | null;
  fps: number;
  inferenceTier: ExecutionProviderTier;
  videoTier: VideoEngineTier;
  backgroundHidden: boolean;
  wakeLockActive: boolean;
  statusNote: string;
}

export interface JobCheckpoint {
  jobId: string;
  fileName: string;
  fileSize: number;
  durationSec: number;
  settings: MosaicSettings;
  stage: 'pass1' | 'pass2' | 'completed';
  completedPass1Sec: number;
  completedPass2Segments: number;
  totalSegments: number;
  updatedAt: number;
  expiresAt: number;
}
