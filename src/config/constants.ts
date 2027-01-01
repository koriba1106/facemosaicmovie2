/**
 * Single Source of Truth for FaceMosaic security limits, mosaic math,
 * tracking parameters, and checkpointing intervals.
 */

export const MEDIA_LIMITS = {
  /** Hard duration cap in seconds (5 minutes) */
  MAX_DURATION_SEC: 300,
  /** Runtime decoded PTS guard with small rounding slack */
  MAX_DECODED_PTS_SEC: 301,
  /** Maximum decoded video frames (5 min * 60 fps + headroom) */
  MAX_VIDEO_FRAMES: 18_600,
  /** File size bounds */
  MIN_FILE_BYTES: 128,
  MOBILE_MAX_FILE_BYTES: 500 * 1024 * 1024, // 500 MB
  DESKTOP_MAX_FILE_BYTES: 1500 * 1024 * 1024, // 1.5 GB
  ABSOLUTE_MAX_FILE_BYTES: 2000 * 1024 * 1024, // 2.0 GB
  /** Resolution / pixel bomb protection */
  MIN_DIMENSION_PX: 16,
  MAX_DIMENSION_PX: 4096,
  MAX_FRAME_PIXELS: 8_847_360, // 4096 x 2160
  MIN_ASPECT_RATIO: 0.1,
  MAX_ASPECT_RATIO: 10.0,
  /** ISO-BMFF / EBML preflight parser caps */
  MAX_CONTAINER_DEPTH: 12,
  MAX_CONTAINER_BOXES: 10_000,
  MAX_SAMPLE_COUNT: 25_000,
  /** Worker watchdog */
  WORKER_HEARTBEAT_MS: 5_000,
  WORKER_STALL_TIMEOUT_MS: 30_000,
  WORKER_INIT_TIMEOUT_MS: 60_000,
} as const;

export const MOSAIC_DEFAULTS = {
  /** Coverage scale percentage: 85% - 200% */
  MIN_SCALE_PCT: 85,
  MAX_SCALE_PCT: 200,
  DEFAULT_SCALE_PCT: 135,
  SAFE_SCALE_HIGH_PCT: 120,
  SAFE_SCALE_STANDARD_PCT: 105,

  /** Coarseness level: 1 (finest) - 10 (coarsest) */
  MIN_COARSENESS: 1,
  MAX_COARSENESS: 10,
  DEFAULT_COARSENESS: 7,

  /** Head-relative block counts mapped from coarseness level 1..10 */
  BLOCKS_AT_LEVEL_1: 11.0,
  BLOCKS_AT_LEVEL_10: 3.0,
  SAFE_BLOCKS_HIGH_MAX: 6.0,
  SAFE_BLOCKS_STANDARD_MAX: 8.0,

  /** Absolute minimum tile width floor for anti-de-anonymization */
  MIN_TILE_PX_FLOOR: 12,
  MIN_TILE_FRAME_HEIGHT_RATIO: 0.015,
  MAX_TILE_PX: 128,

  /** Base anatomical padding added around detected head box before scale */
  BASE_PAD_X_RATIO: 0.2,
  BASE_PAD_TOP_RATIO: 0.25,
  BASE_PAD_BOTTOM_RATIO: 0.2,

  /** Anti-temporal-super-resolution shader parameters */
  CONTRAST_BLEND_BETA: 0.4, // blend tile color toward head ROI mean
  COLOR_QUANTIZE_STEPS: 11, // ~step size 24 in 0..255
  OUTWARD_FEATHER_RATIO: 0.06,
} as const;

export const TRACKING_CONFIG = {
  /** Two-stage ByteTrack thresholds */
  HIGH_CONF_THRESHOLD: 0.42,
  LOW_CONF_THRESHOLD: 0.14,
  HIGH_SENSITIVITY_HIGH_CONF: 0.28,
  HIGH_SENSITIVITY_LOW_CONF: 0.1,
  BODY_PRIOR_CONF: 0.2,
  NMS_IOU_THRESHOLD: 0.55,
  /** Maximum coasting duration without observation (seconds) */
  MAX_LOST_SEC: 0.6,
  /** Maximum tracklet stitching gap (seconds) */
  MAX_STITCH_GAP_SEC: 0.5,
  /** Pre-roll and post-roll anti-leak padding (seconds) */
  PRE_ROLL_SEC: 0.15,
  POST_ROLL_SEC: 0.2,
  /** Max gap uncertainty expansion multiplier */
  MAX_GAP_EXPANSION: 1.45,
  GAP_EXPANSION_PER_FRAME: 0.05,
  /** Velocity-adaptive motion-blur expansion factor (seconds of shutter) */
  MOTION_BLUR_SHUTTER_SEC: 0.025,
  /** Scene cut detection thresholds */
  SCENE_CUT_HIST_DIST: 0.42,
  SCENE_CUT_LUMA_MAE: 28 / 255,
  SCENE_CUT_MIN_INLIER_RATIO: 0.22,
  /** Adaptive tiling trigger threshold (head width / frame width) */
  SMALL_HEAD_TILING_RATIO: 0.025,
  /** 2x2 tile artifact guards: reject giant or inner-border-clipped tile crops */
  TILE_MAX_BOX_RATIO: 0.4,
  TILE_INNER_BORDER_MARGIN: 0.02,
  /** Reject extreme non-head aspect ratios (wall pipes, narrow bars) */
  MIN_HEAD_ASPECT_RATIO: 0.35,
  MAX_HEAD_ASPECT_RATIO: 2.8,
  /** Track confirmation gate (suppresses flickering non-human false positives) */
  DEFAULT_MIN_TRACK_HITS: 3,
  DEFAULT_MIN_TRACK_MEAN_CONF: 0.4,
  DEFAULT_STRONG_TRACK_PEAK_CONF: 0.85,
  /** One-Euro Filter defaults & containment jump cap */
  ONE_EURO_MIN_CUTOFF: 1.5,
  ONE_EURO_BETA: 0.08,
  ONE_EURO_D_CUTOFF: 1.0,
  ONE_EURO_MAX_CONTAINMENT_MULTIPLIER: 1.45,
  ONE_EURO_JUMP_SNAP_MIN: 0.08,
  ONE_EURO_JUMP_SNAP_BOX_RATIO: 0.6,
  /** Cap velocity-adaptive motion-blur expansion relative to box size */
  MAX_MOTION_BLUR_BOX_RATIO: 0.5,
} as const;

export const CHECKPOINT_CONFIG = {
  /** Unified checkpoint interval for Pass 1 & Pass 2 */
  SEGMENT_DURATION_SEC: 15,
  /** Ephemeral OPFS session TTL (24 hours) */
  SESSION_TTL_MS: 24 * 60 * 60 * 1000,
  OPFS_ROOT_DIR: 'ephemeral-sessions',
  IDB_NAME: 'facemosaic_checkpoints_v1',
  IDB_STORE: 'jobs',
} as const;

/** DEIMv2-Wholebody34 class IDs (Apache-2.0, PINTO0309) */
export const WHOLEBODY34_CLASSES = {
  BODY: 0,
  HEAD: 7,
  FRONT: 8,
  RIGHT_FRONT: 9,
  RIGHT_SIDE: 10,
  RIGHT_BACK: 11,
  BACK: 12,
  LEFT_BACK: 13,
  LEFT_SIDE: 14,
  LEFT_FRONT: 15,
  FACE: 16,
  SHOULDER: 22,
} as const;

export const HEAD_DIRECTION_CLASSES = new Set<number>([
  WHOLEBODY34_CLASSES.FRONT,
  WHOLEBODY34_CLASSES.RIGHT_FRONT,
  WHOLEBODY34_CLASSES.RIGHT_SIDE,
  WHOLEBODY34_CLASSES.RIGHT_BACK,
  WHOLEBODY34_CLASSES.BACK,
  WHOLEBODY34_CLASSES.LEFT_BACK,
  WHOLEBODY34_CLASSES.LEFT_SIDE,
  WHOLEBODY34_CLASSES.LEFT_FRONT,
]);

/** Computes target blocks across head width for a coarseness level (1..10). */
export function coarsenessToBlocksAcrossHead(level: number): number {
  const clamped = Math.max(MOSAIC_DEFAULTS.MIN_COARSENESS, Math.min(MOSAIC_DEFAULTS.MAX_COARSENESS, level));
  const t = (clamped - 1) / (MOSAIC_DEFAULTS.MAX_COARSENESS - 1);
  return MOSAIC_DEFAULTS.BLOCKS_AT_LEVEL_1 + t * (MOSAIC_DEFAULTS.BLOCKS_AT_LEVEL_10 - MOSAIC_DEFAULTS.BLOCKS_AT_LEVEL_1);
}

/** Computes effective tile pixel size for a head box width in pixels. */
export function computeEffectiveTilePx(
  headWidthPx: number,
  frameHeightPx: number,
  coarsenessLevel: number,
  mode: 'adaptive' | 'fixed',
  fixedTilePx = 24,
): number {
  const minFloor = Math.max(
    MOSAIC_DEFAULTS.MIN_TILE_PX_FLOOR,
    Math.ceil(frameHeightPx * MOSAIC_DEFAULTS.MIN_TILE_FRAME_HEIGHT_RATIO),
  );
  if (mode === 'fixed') {
    return Math.max(minFloor, Math.min(MOSAIC_DEFAULTS.MAX_TILE_PX, Math.round(fixedTilePx)));
  }
  const blocks = coarsenessToBlocksAcrossHead(coarsenessLevel);
  const adaptivePx = Math.ceil(Math.max(headWidthPx, minFloor) / blocks);
  return Math.max(minFloor, Math.min(MOSAIC_DEFAULTS.MAX_TILE_PX, adaptivePx));
}
