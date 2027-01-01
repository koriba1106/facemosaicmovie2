import { MOSAIC_DEFAULTS, computeEffectiveTilePx } from '../config/constants';
import type {
  Detection,
  DetectionSource,
  ManualOverride,
  MosaicMaskItem,
  MosaicSettings,
} from '../types/domain';

export const MAX_SHADER_MASKS = 48;

export type VideoRotation = 0 | 90 | 180 | 270;

export interface MaskShaderData {
  /** Number of active masks (<= MAX_SHADER_MASKS) */
  count: number;
  /** Packed vec4[MAX_SHADER_MASKS]: [cx, cy, rx, ry] in normalized upright [0..1] coords */
  centerRadius: Float32Array;
  /** Packed vec4[MAX_SHADER_MASKS]: [tilePx, trackSeed, featherRatio, styleFlag] */
  params: Float32Array;
  /** Computed effective tile sizes in px for diagnostics / privacy verification */
  effectiveTilePxList: number[];
}

export interface MosaicRenderOptions {
  masks: readonly MosaicMaskItem[];
  settings: MosaicSettings;
  rotation?: VideoRotation;
  flip?: boolean;
  isHdr?: boolean;
}

export interface PreviewRenderOptions {
  rotation?: VideoRotation;
  flip?: boolean;
  isHdr?: boolean;
  showOriginalWithBoxes?: boolean;
  manualOverrides?: readonly ManualOverride[];
  timeSec?: number;
  renderer?: IrreversibleMosaicRenderer;
}

export type MosaicSourceImage =
  | VideoFrame
  | ImageBitmap
  | HTMLVideoElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | HTMLImageElement;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Pure upright UV -> coded texture UV rotation (+ optional horizontal flip) transform.
 * Maps upright normalized coordinates (u, v) in [0, 1]^2 (origin top-left)
 * into coded source texture coordinates (su, sv) for clockwise rotation followed by
 * horizontal flip metadata (so inverse applies horizontal flip before rotation).
 */
export function transformUprightUv(
  u: number,
  v: number,
  rotation: VideoRotation,
  flip = false,
): { su: number; sv: number } {
  const fu = flip ? 1 - u : u;
  switch (rotation) {
    case 90:
      return { su: v, sv: 1 - fu };
    case 180:
      return { su: 1 - fu, sv: 1 - v };
    case 270:
      return { su: 1 - v, sv: fu };
    case 0:
    default:
      return { su: fu, sv: v };
  }
}

/**
 * Deterministic per-track hash in [0, 1) used for track-consistent mosaic grid snapping
 * so tile boundaries stay locked to the tracked head and resist multi-frame super-resolution.
 */
export function computeTrackGridSeed(trackId: number): number {
  const x = Math.sin(trackId * 12.9898 + 78.233) * 43758.5453123;
  return x - Math.floor(x);
}

function hashStringToId(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 100_000 + (Math.abs(h) % 900_000);
}

function mapDetectionSourceToTrackSource(
  source: DetectionSource,
): MosaicMaskItem['source'] {
  if (source === 'manual') return 'manual';
  if (source === 'body_prior') return 'body_prior';
  return 'detected';
}

/**
 * Converts a normalized upright Detection box into an anatomically padded,
 * scale-adjusted elliptical/capsule MosaicMaskItem.
 */
export function detectionToMosaicMask(
  det: Detection,
  settings: MosaicSettings,
  trackId = 1,
): MosaicMaskItem {
  const x1 = clamp(Math.min(det.x1, det.x2), 0, 1);
  const y1 = clamp(Math.min(det.y1, det.y2), 0, 1);
  const x2 = clamp(Math.max(det.x1, det.x2), 0, 1);
  const y2 = clamp(Math.max(det.y1, det.y2), 0, 1);

  const w = Math.max(1e-4, x2 - x1);
  const h = Math.max(1e-4, y2 - y1);

  const padX = w * MOSAIC_DEFAULTS.BASE_PAD_X_RATIO;
  const padTop = h * MOSAIC_DEFAULTS.BASE_PAD_TOP_RATIO;
  const padBottom = h * MOSAIC_DEFAULTS.BASE_PAD_BOTTOM_RATIO;

  const px1 = x1 - padX;
  const px2 = x2 + padX;
  const py1 = y1 - padTop;
  const py2 = y2 + padBottom;

  const cx = (px1 + px2) * 0.5;
  const cy = (py1 + py2) * 0.5;

  const scale =
    clamp(settings.scalePct, MOSAIC_DEFAULTS.MIN_SCALE_PCT, MOSAIC_DEFAULTS.MAX_SCALE_PCT) / 100;
  const rx = Math.max(1e-4, (px2 - px1) * 0.5 * scale);
  const ry = Math.max(1e-4, (py2 - py1) * 0.5 * scale);

  return {
    cx,
    cy,
    rx,
    ry,
    baseHeadW: w,
    trackId,
    source: mapDetectionSourceToTrackSource(det.source),
    conf: det.conf,
  };
}

function boxIoU(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number },
): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Applies active manual overrides (if provided) and converts detections to MosaicMaskItems.
 */
export function detectionsToMosaicMasks(
  detections: readonly Detection[],
  settings: MosaicSettings,
  manualOverrides?: readonly ManualOverride[],
  timeSec?: number,
): MosaicMaskItem[] {
  const activeOverrides =
    manualOverrides && typeof timeSec === 'number'
      ? manualOverrides.filter((ov) => timeSec >= ov.startSec && timeSec <= ov.endSec)
      : [];

  const excludes = activeOverrides.filter((ov) => ov.action === 'exclude');
  const adds = activeOverrides.filter((ov) => ov.action === 'add');

  const masks: MosaicMaskItem[] = [];
  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    if (!det) continue;
    const cx = (det.x1 + det.x2) * 0.5;
    const cy = (det.y1 + det.y2) * 0.5;
    const excluded = excludes.some((ov) => {
      const inside = cx >= ov.box.x1 && cx <= ov.box.x2 && cy >= ov.box.y1 && cy <= ov.box.y2;
      return inside || boxIoU(det, ov.box) > 0.35;
    });
    if (excluded) continue;
    masks.push(detectionToMosaicMask(det, settings, i + 1));
  }

  // Manual add overrides use the exact 1.06x outward margin as Pass 2 (bidirectionalPost.ts)
  // so Step 2 live preview matches the exported MP4 1:1.
  const MANUAL_OUTWARD_MARGIN = 1.06;
  for (const ov of adds) {
    const x1 = clamp(Math.min(ov.box.x1, ov.box.x2), 0, 1);
    const y1 = clamp(Math.min(ov.box.y1, ov.box.y2), 0, 1);
    const x2 = clamp(Math.max(ov.box.x1, ov.box.x2), 0, 1);
    const y2 = clamp(Math.max(ov.box.y1, ov.box.y2), 0, 1);
    const bw = Math.max(1e-4, x2 - x1);
    const bh = Math.max(1e-4, y2 - y1);
    masks.push({
      cx: clamp(0.5 * (x1 + x2), 0, 1),
      cy: clamp(0.5 * (y1 + y2), 0, 1),
      rx: clamp(0.5 * bw * MANUAL_OUTWARD_MARGIN, 1e-4, 0.75),
      ry: clamp(0.5 * bh * MANUAL_OUTWARD_MARGIN, 1e-4, 0.75),
      baseHeadW: bw,
      trackId: hashStringToId(ov.id),
      source: 'manual',
      conf: 1.0,
    });
  }

  return masks;
}

/**
 * Pure helper that packs MosaicMaskItems into GPU uniform arrays with
 * per-head adaptive tile sizing, deterministic track seeds, feathering, and style flags.
 */
export function buildMaskShaderData(
  masks: readonly MosaicMaskItem[],
  frameWidth: number,
  frameHeight: number,
  settings: MosaicSettings,
): MaskShaderData {
  const centerRadius = new Float32Array(MAX_SHADER_MASKS * 4);
  const params = new Float32Array(MAX_SHADER_MASKS * 4);
  const effectiveTilePxList: number[] = [];

  const safeW = Math.max(1, frameWidth);
  const safeH = Math.max(1, frameHeight);

  // If more than MAX_SHADER_MASKS exist, prioritize larger heads first
  const ordered =
    masks.length > MAX_SHADER_MASKS
      ? [...masks].sort((a, b) => b.rx * b.ry - a.rx * a.ry).slice(0, MAX_SHADER_MASKS)
      : masks;

  const styleFlag = settings.style === 'solid_mask' ? 1.0 : 0.0;
  const featherRatio = MOSAIC_DEFAULTS.OUTWARD_FEATHER_RATIO;

  let count = 0;
  for (let i = 0; i < ordered.length && count < MAX_SHADER_MASKS; i++) {
    const m = ordered[i];
    if (!m) continue;

    const rx = Math.max(1e-4, m.rx);
    const ry = Math.max(1e-4, m.ry);
    const baseHeadPx = Math.max(1, m.baseHeadW * safeW);
    const tilePx = computeEffectiveTilePx(
      baseHeadPx,
      safeH,
      settings.coarseness,
      settings.sizingMode,
      settings.fixedTilePx,
    );
    const trackSeed = computeTrackGridSeed(m.trackId);

    const offset = count * 4;
    centerRadius[offset] = m.cx;
    centerRadius[offset + 1] = m.cy;
    centerRadius[offset + 2] = rx;
    centerRadius[offset + 3] = ry;

    params[offset] = tilePx;
    params[offset + 1] = trackSeed;
    params[offset + 2] = featherRatio;
    params[offset + 3] = styleFlag;

    effectiveTilePxList.push(tilePx);
    count++;
  }

  return {
    count,
    centerRadius,
    params,
    effectiveTilePxList,
  };
}

const VERTEX_SHADER_SOURCE = `#version 300 es
precision highp float;

out vec2 v_uv;

void main() {
  // Fullscreen triangle covering clip space [-1, 1] x [-1, 1]
  // Maps clip (-1, +1) -> uv (0, 0) [top-left] and clip (+1, -1) -> uv (1, 1) [bottom-right]
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  gl_Position = vec4(pos, 0.0, 1.0);
  v_uv = vec2((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
}
`;

const FRAGMENT_SHADER_SOURCE = `#version 300 es
precision highp float;

#define MAX_MASKS ${MAX_SHADER_MASKS}

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform int u_rotation;
uniform float u_flip;
uniform int u_isHdr;
uniform int u_maskCount;
uniform float u_contrastBeta;
uniform float u_quantizeSteps;
uniform vec4 u_maskCenterRadius[MAX_MASKS];
uniform vec4 u_maskParams[MAX_MASKS];

in vec2 v_uv;
out vec4 outColor;

// Column-major ITU-R BT.2020 linear -> BT.709 linear conversion matrix
const mat3 BT2020_TO_BT709 = mat3(
   1.6604910, -0.1245505, -0.0181508,
  -0.5876411,  1.1328999, -0.1005789,
  -0.0728499, -0.0083494,  1.1187297
);

vec2 uprightToSourceUv(vec2 uv) {
  float u = (u_flip > 0.5) ? (1.0 - uv.x) : uv.x;
  float v = uv.y;
  if (u_rotation == 90) {
    return vec2(v, 1.0 - u);
  } else if (u_rotation == 180) {
    return vec2(1.0 - u, 1.0 - v);
  } else if (u_rotation == 270) {
    return vec2(1.0 - v, u);
  }
  return vec2(u, v);
}

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 sampleUprightColor(vec2 uv) {
  vec2 clampedUv = clamp(uv, vec2(0.0005), vec2(0.9995));
  vec2 srcUv = uprightToSourceUv(clampedUv);
  vec3 c = texture(u_tex, srcUv).rgb;
  if (u_isHdr == 1) {
    vec3 lin2020 = pow(max(c, vec3(0.0)), vec3(2.2));
    vec3 lin709 = max(BT2020_TO_BT709 * lin2020, vec3(0.0));
    vec3 mapped = acesToneMap(lin709 * 1.15);
    c = pow(mapped, vec3(1.0 / 2.2));
  }
  return c;
}

float capsuleDist(vec2 rel) {
  vec2 a = max(abs(rel), vec2(1e-6));
  return pow(pow(a.x, 2.4) + pow(a.y, 2.4), 1.0 / 2.4);
}

vec3 sampleRoiMean(vec2 center, vec2 radius) {
  vec3 sum = vec3(0.0);
  for (int iy = -1; iy <= 1; iy++) {
    for (int ix = -1; ix <= 1; ix++) {
      vec2 offset = vec2(float(ix), float(iy)) * 0.55;
      sum += sampleUprightColor(center + offset * radius);
    }
  }
  return sum * (1.0 / 9.0);
}

void main() {
  vec3 baseColor = sampleUprightColor(v_uv);

  if (u_maskCount <= 0) {
    outColor = vec4(baseColor, 1.0);
    return;
  }

  float bestAlpha = 0.0;
  int bestIdx = -1;
  float bestTilePx = 0.0;

  for (int i = 0; i < MAX_MASKS; i++) {
    if (i >= u_maskCount) break;
    vec4 cr = u_maskCenterRadius[i];
    vec4 mp = u_maskParams[i];
    vec2 center = cr.xy;
    vec2 radius = max(cr.zw, vec2(1e-4));
    float feather = max(mp.z, 0.001);

    vec2 rel = (v_uv - center) / radius;
    float d = capsuleDist(rel);
    if (d >= 1.0 + feather) {
      continue;
    }

    // 100% opaque interior (d <= 1.0); outward-only feathering for d in (1.0, 1.0 + feather)
    float alpha = (d <= 1.0) ? 1.0 : (1.0 - smoothstep(1.0, 1.0 + feather, d));
    float tilePx = mp.x;
    if (alpha > bestAlpha || (alpha == bestAlpha && tilePx > bestTilePx)) {
      bestAlpha = alpha;
      bestIdx = i;
      bestTilePx = tilePx;
    }
  }

  if (bestIdx < 0 || bestAlpha <= 0.0001) {
    outColor = vec4(baseColor, 1.0);
    return;
  }

  vec4 cr = u_maskCenterRadius[bestIdx];
  vec4 mp = u_maskParams[bestIdx];
  vec2 center = cr.xy;
  vec2 radius = max(cr.zw, vec2(1e-4));
  float tilePx = max(mp.x, 12.0);
  float trackSeed = mp.y;
  float styleFlag = mp.w;

  vec3 roiMean = sampleRoiMean(center, radius);
  vec3 mosaicColor;

  if (styleFlag > 0.5) {
    // Information-theoretic solid opaque mask: single quantized mean color
    mosaicColor = floor(roiMean * u_quantizeSteps + 0.5) / u_quantizeSteps;
  } else {
    // Track-consistent grid snapping anchored to tracked head center + deterministic track phase
    vec2 pixelPos = v_uv * u_resolution;
    vec2 phase = vec2(trackSeed, fract(trackSeed * 17.317));
    vec2 anchor = center * u_resolution + phase * tilePx;
    vec2 tileIndex = floor((pixelPos - anchor) / tilePx);
    vec2 tileOriginPx = tileIndex * tilePx + anchor;

    // 4x4 stratified area-averaged sampling inside each macro-grid tile
    vec3 tileSum = vec3(0.0);
    float subStep = tilePx * 0.25;
    for (int sy = 0; sy < 4; sy++) {
      for (int sx = 0; sx < 4; sx++) {
        vec2 samplePx = tileOriginPx + (vec2(float(sx), float(sy)) + 0.5) * subStep;
        vec2 sampleUv = samplePx / u_resolution;
        tileSum += sampleUprightColor(sampleUv);
      }
    }
    vec3 tileAvg = tileSum * (1.0 / 16.0);

    // Contrast compression toward head ROI mean color
    vec3 compressed = mix(tileAvg, roiMean, u_contrastBeta);

    // Coarse color quantization
    mosaicColor = floor(compressed * u_quantizeSteps + 0.5) / u_quantizeSteps;
  }

  vec3 finalColor = mix(baseColor, mosaicColor, bestAlpha);
  outColor = vec4(finalColor, 1.0);
}
`;

function createDrawingCanvas(width: number, height: number): HTMLCanvasElement | OffscreenCanvas {
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(width, height);
  }
  if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    return c;
  }
  throw new Error('No canvas implementation available in this environment.');
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL2 shader');
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? 'Unknown shader error';
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile failed: ${log}`);
  }
  return shader;
}

interface GlState {
  gl: WebGL2RenderingContext;
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  texture: WebGLTexture;
  uTex: WebGLUniformLocation | null;
  uResolution: WebGLUniformLocation | null;
  uRotation: WebGLUniformLocation | null;
  uFlip: WebGLUniformLocation | null;
  uIsHdr: WebGLUniformLocation | null;
  uMaskCount: WebGLUniformLocation | null;
  uContrastBeta: WebGLUniformLocation | null;
  uQuantizeSteps: WebGLUniformLocation | null;
  uMaskCenterRadius: WebGLUniformLocation | null;
  uMaskParams: WebGLUniformLocation | null;
}

function isClosedSourceImage(source: MosaicSourceImage): boolean {
  if (typeof VideoFrame !== 'undefined' && source instanceof VideoFrame) {
    return source.codedWidth === 0 || source.codedHeight === 0;
  }
  if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) {
    return source.width === 0 || source.height === 0;
  }
  if ('codedWidth' in source && typeof source.codedWidth === 'number') {
    return source.codedWidth === 0 || ('codedHeight' in source && source.codedHeight === 0);
  }
  if (typeof HTMLVideoElement !== 'undefined' && source instanceof HTMLVideoElement) {
    return source.videoWidth === 0 || source.videoHeight === 0;
  }
  if ('width' in source && typeof source.width === 'number') {
    return source.width === 0 || ('height' in source && source.height === 0);
  }
  return false;
}

/**
 * High-performance GPU (WebGL2) + CPU (Canvas2D fallback) irreversible mosaic renderer.
 * Implements upright rotation baking, HDR BT.2020->BT.709 ACES tone mapping,
 * scale-adaptive 4x4 area-averaged macro-tiles, ROI contrast compression,
 * coarse quantization, track-locked grid snapping, and 100% opaque interior masks.
 */
export class IrreversibleMosaicRenderer {
  private width: number;
  private height: number;
  private canvas: HTMLCanvasElement | OffscreenCanvas;
  private glState: GlState | null = null;
  private ctx2d: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null = null;
  private disposed = false;
  private contextLostHandler: ((e: Event) => void) | null = null;

  constructor(width: number, height: number, preferCanvas2d = false) {
    this.width = Math.max(2, Math.round(width));
    this.height = Math.max(2, Math.round(height));
    this.canvas = createDrawingCanvas(this.width, this.height);

    if (!preferCanvas2d) {
      this.tryInitWebGl2();
    }
    if (!this.glState) {
      this.initCanvas2dFallback();
    }
  }

  public getBackend(): 'webgl2' | 'canvas2d' {
    return this.glState ? 'webgl2' : 'canvas2d';
  }

  public getCanvas(): HTMLCanvasElement | OffscreenCanvas {
    return this.canvas;
  }

  public getWidth(): number {
    return this.width;
  }

  public getHeight(): number {
    return this.height;
  }

  public resize(width: number, height: number): void {
    const nextW = Math.max(2, Math.round(width));
    const nextH = Math.max(2, Math.round(height));
    if (nextW === this.width && nextH === this.height) {
      return;
    }
    this.width = nextW;
    this.height = nextH;
    this.canvas.width = nextW;
    this.canvas.height = nextH;
    if (this.glState) {
      this.glState.gl.viewport(0, 0, nextW, nextH);
    }
  }

  private tryInitWebGl2(): void {
    try {
      const gl = this.canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: true,
        powerPreference: 'high-performance',
      }) as WebGL2RenderingContext | null;
      if (!gl) {
        return;
      }

      const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SOURCE);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE);
      const program = gl.createProgram();
      if (!program) {
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        return;
      }
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);

      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        gl.deleteProgram(program);
        return;
      }

      const vao = gl.createVertexArray();
      const texture = gl.createTexture();
      if (!vao || !texture) {
        if (vao) gl.deleteVertexArray(vao);
        if (texture) gl.deleteTexture(texture);
        gl.deleteProgram(program);
        return;
      }

      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);

      this.glState = {
        gl,
        program,
        vao,
        texture,
        uTex: gl.getUniformLocation(program, 'u_tex'),
        uResolution: gl.getUniformLocation(program, 'u_resolution'),
        uRotation: gl.getUniformLocation(program, 'u_rotation'),
        uFlip: gl.getUniformLocation(program, 'u_flip'),
        uIsHdr: gl.getUniformLocation(program, 'u_isHdr'),
        uMaskCount: gl.getUniformLocation(program, 'u_maskCount'),
        uContrastBeta: gl.getUniformLocation(program, 'u_contrastBeta'),
        uQuantizeSteps: gl.getUniformLocation(program, 'u_quantizeSteps'),
        uMaskCenterRadius: gl.getUniformLocation(program, 'u_maskCenterRadius'),
        uMaskParams: gl.getUniformLocation(program, 'u_maskParams'),
      };

      this.contextLostHandler = (e: Event) => {
        e.preventDefault();
        this.switchToCanvas2dFallback();
      };
      if ('addEventListener' in this.canvas) {
        this.canvas.addEventListener('webglcontextlost', this.contextLostHandler);
      }
    } catch {
      this.glState = null;
    }
  }

  private initCanvas2dFallback(): void {
    const ctx = this.canvas.getContext('2d', {
      alpha: false,
      willReadFrequently: true,
    }) as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
    if (!ctx) {
      // Canvas may already have a failed WebGL context attached; create fresh canvas
      this.canvas = createDrawingCanvas(this.width, this.height);
      const freshCtx = this.canvas.getContext('2d', {
        alpha: false,
        willReadFrequently: true,
      }) as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
      if (!freshCtx) {
        throw new Error('Failed to initialize Canvas2D fallback context.');
      }
      this.ctx2d = freshCtx;
      return;
    }
    this.ctx2d = ctx;
  }

  private switchToCanvas2dFallback(): void {
    this.releaseGlResources(false);
    this.canvas = createDrawingCanvas(this.width, this.height);
    this.initCanvas2dFallback();
  }

  public render(source: MosaicSourceImage, options: MosaicRenderOptions): void {
    if (this.disposed) {
      throw new Error('IrreversibleMosaicRenderer has been disposed.');
    }
    if (isClosedSourceImage(source)) {
      return;
    }

    const rotation: VideoRotation = options.rotation ?? 0;
    const flip = Boolean(options.flip);
    const isHdr = Boolean(options.isHdr);
    const shaderData = buildMaskShaderData(options.masks, this.width, this.height, options.settings);

    if (this.glState) {
      if (this.glState.gl.isContextLost()) {
        this.switchToCanvas2dFallback();
      } else {
        try {
          this.renderWebGl2(source, shaderData, rotation, flip, isHdr);
          return;
        } catch {
          this.switchToCanvas2dFallback();
        }
      }
    }

    this.renderCanvas2d(source, shaderData, rotation, flip);
  }

  private renderWebGl2(
    source: MosaicSourceImage,
    shaderData: MaskShaderData,
    rotation: VideoRotation,
    flip: boolean,
    isHdr: boolean,
  ): void {
    const state = this.glState;
    if (!state) return;
    const { gl } = state;

    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(state.program);
    gl.bindVertexArray(state.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, state.texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      source as TexImageSource,
    );

    if (state.uTex) gl.uniform1i(state.uTex, 0);
    if (state.uResolution) gl.uniform2f(state.uResolution, this.width, this.height);
    if (state.uRotation) gl.uniform1i(state.uRotation, rotation);
    if (state.uFlip) gl.uniform1f(state.uFlip, flip ? 1.0 : 0.0);
    if (state.uIsHdr) gl.uniform1i(state.uIsHdr, isHdr ? 1 : 0);
    if (state.uMaskCount) gl.uniform1i(state.uMaskCount, shaderData.count);
    if (state.uContrastBeta) gl.uniform1f(state.uContrastBeta, MOSAIC_DEFAULTS.CONTRAST_BLEND_BETA);
    if (state.uQuantizeSteps) gl.uniform1f(state.uQuantizeSteps, MOSAIC_DEFAULTS.COLOR_QUANTIZE_STEPS);
    if (state.uMaskCenterRadius) gl.uniform4fv(state.uMaskCenterRadius, shaderData.centerRadius);
    if (state.uMaskParams) gl.uniform4fv(state.uMaskParams, shaderData.params);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  private renderCanvas2d(
    source: MosaicSourceImage,
    shaderData: MaskShaderData,
    rotation: VideoRotation,
    flip: boolean,
  ): void {
    const ctx = this.ctx2d;
    if (!ctx) return;

    drawUprightTo2dContext(ctx, source, this.width, this.height, rotation, flip);

    if (shaderData.count === 0) {
      return;
    }

    const beta = MOSAIC_DEFAULTS.CONTRAST_BLEND_BETA;
    const quantSteps = MOSAIC_DEFAULTS.COLOR_QUANTIZE_STEPS;

    for (let i = 0; i < shaderData.count; i++) {
      const off = i * 4;
      const cx = shaderData.centerRadius[off] ?? 0;
      const cy = shaderData.centerRadius[off + 1] ?? 0;
      const rx = Math.max(1e-4, shaderData.centerRadius[off + 2] ?? 0.01);
      const ry = Math.max(1e-4, shaderData.centerRadius[off + 3] ?? 0.01);
      const tilePx = Math.max(12, shaderData.params[off] ?? 16);
      const trackSeed = shaderData.params[off + 1] ?? 0;
      const feather = shaderData.params[off + 2] ?? MOSAIC_DEFAULTS.OUTWARD_FEATHER_RATIO;
      const styleFlag = shaderData.params[off + 3] ?? 0;

      const reach = 1 + feather;
      const x0 = Math.max(0, Math.floor((cx - rx * reach) * this.width));
      const y0 = Math.max(0, Math.floor((cy - ry * reach) * this.height));
      const x1 = Math.min(this.width, Math.ceil((cx + rx * reach) * this.width));
      const y1 = Math.min(this.height, Math.ceil((cy + ry * reach) * this.height));

      const roiW = x1 - x0;
      const roiH = y1 - y0;
      if (roiW <= 0 || roiH <= 0) continue;

      const imgData = ctx.getImageData(x0, y0, roiW, roiH);
      const data = imgData.data;

      // Compute ROI mean color
      let meanR = 0;
      let meanG = 0;
      let meanB = 0;
      let meanCount = 0;
      const stride = Math.max(1, Math.floor(Math.min(roiW, roiH) / 16));
      for (let py = 0; py < roiH; py += stride) {
        for (let px = 0; px < roiW; px += stride) {
          const idx = (py * roiW + px) * 4;
          meanR += data[idx] ?? 0;
          meanG += data[idx + 1] ?? 0;
          meanB += data[idx + 2] ?? 0;
          meanCount++;
        }
      }
      if (meanCount > 0) {
        meanR /= meanCount;
        meanG /= meanCount;
        meanB /= meanCount;
      }

      const quantizeChannel = (v255: number): number => {
        const norm = clamp(v255 / 255, 0, 1);
        return Math.round((Math.floor(norm * quantSteps + 0.5) / quantSteps) * 255);
      };

      const solidR = quantizeChannel(meanR);
      const solidG = quantizeChannel(meanG);
      const solidB = quantizeChannel(meanB);

      // Track-locked tile accumulators for area-averaged mosaic
      const phaseX = trackSeed;
      const phaseY = trackSeed * 17.317 - Math.floor(trackSeed * 17.317);
      const anchorX = cx * this.width + phaseX * tilePx;
      const anchorY = cy * this.height + phaseY * tilePx;

      const tileSums = new Map<string, [number, number, number, number]>();
      if (styleFlag <= 0.5) {
        for (let py = 0; py < roiH; py++) {
          const gy = Math.floor((y0 + py - anchorY) / tilePx);
          for (let px = 0; px < roiW; px++) {
            const gx = Math.floor((x0 + px - anchorX) / tilePx);
            const key = `${gx},${gy}`;
            const idx = (py * roiW + px) * 4;
            const acc = tileSums.get(key);
            if (acc) {
              acc[0] += data[idx] ?? 0;
              acc[1] += data[idx + 1] ?? 0;
              acc[2] += data[idx + 2] ?? 0;
              acc[3] += 1;
            } else {
              tileSums.set(key, [data[idx] ?? 0, data[idx + 1] ?? 0, data[idx + 2] ?? 0, 1]);
            }
          }
        }
      }

      // Write back opaque interior + outward-only feathered pixels
      for (let py = 0; py < roiH; py++) {
        const v = (y0 + py + 0.5) / this.height;
        const relY = Math.max(Math.abs((v - cy) / ry), 1e-6);
        const relYPow = Math.pow(relY, 2.4);
        const gy = Math.floor((y0 + py - anchorY) / tilePx);

        for (let px = 0; px < roiW; px++) {
          const u = (x0 + px + 0.5) / this.width;
          const relX = Math.max(Math.abs((u - cx) / rx), 1e-6);
          const d = Math.pow(Math.pow(relX, 2.4) + relYPow, 1 / 2.4);
          if (d >= reach) continue;

          let alpha = 1.0;
          if (d > 1.0) {
            const t = clamp((d - 1.0) / Math.max(feather, 1e-4), 0, 1);
            const smooth = t * t * (3 - 2 * t);
            alpha = 1.0 - smooth;
          }

          let mr = solidR;
          let mg = solidG;
          let mb = solidB;
          if (styleFlag <= 0.5) {
            const gx = Math.floor((x0 + px - anchorX) / tilePx);
            const acc = tileSums.get(`${gx},${gy}`);
            if (acc && acc[3] > 0) {
              const avgR = acc[0] / acc[3];
              const avgG = acc[1] / acc[3];
              const avgB = acc[2] / acc[3];
              mr = quantizeChannel(avgR * (1 - beta) + meanR * beta);
              mg = quantizeChannel(avgG * (1 - beta) + meanG * beta);
              mb = quantizeChannel(avgB * (1 - beta) + meanB * beta);
            }
          }

          const idx = (py * roiW + px) * 4;
          if (alpha >= 1.0) {
            data[idx] = mr;
            data[idx + 1] = mg;
            data[idx + 2] = mb;
            data[idx + 3] = 255;
          } else {
            const inv = 1 - alpha;
            data[idx] = Math.round((data[idx] ?? 0) * inv + mr * alpha);
            data[idx + 1] = Math.round((data[idx + 1] ?? 0) * inv + mg * alpha);
            data[idx + 2] = Math.round((data[idx + 2] ?? 0) * inv + mb * alpha);
            data[idx + 3] = 255;
          }
        }
      }

      ctx.putImageData(imgData, x0, y0);
    }
  }

  private releaseGlResources(loseContext: boolean): void {
    if (this.contextLostHandler && 'removeEventListener' in this.canvas) {
      this.canvas.removeEventListener('webglcontextlost', this.contextLostHandler);
      this.contextLostHandler = null;
    }
    if (!this.glState) return;
    const { gl, program, vao, texture } = this.glState;
    try {
      gl.deleteTexture(texture);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
      if (loseContext) {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      }
    } catch {
      // Ignore cleanup errors on lost context
    }
    this.glState = null;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.releaseGlResources(true);
    this.ctx2d = null;
  }
}

/**
 * Draws any image source upright onto a 2D canvas context according to clockwise rotation
 * followed by optional horizontal flip metadata.
 */
export function drawUprightTo2dContext(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  source: MosaicSourceImage,
  destWidth: number,
  destHeight: number,
  rotation: VideoRotation = 0,
  flip = false,
): void {
  if (isClosedSourceImage(source)) {
    return;
  }
  ctx.save();
  if (flip) {
    ctx.translate(destWidth, 0);
    ctx.scale(-1, 1);
  }
  if (rotation === 90) {
    ctx.translate(destWidth, 0);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(source as CanvasImageSource, 0, 0, destHeight, destWidth);
  } else if (rotation === 180) {
    ctx.translate(destWidth, destHeight);
    ctx.rotate(Math.PI);
    ctx.drawImage(source as CanvasImageSource, 0, 0, destWidth, destHeight);
  } else if (rotation === 270) {
    ctx.translate(0, destHeight);
    ctx.rotate(-Math.PI / 2);
    ctx.drawImage(source as CanvasImageSource, 0, 0, destHeight, destWidth);
  } else {
    ctx.drawImage(source as CanvasImageSource, 0, 0, destWidth, destHeight);
  }
  ctx.restore();
}

const DETECTION_OVERLAY_COLORS: Record<DetectionSource, { stroke: string; label: string }> = {
  head: { stroke: '#22c55e', label: 'HEAD' },
  face: { stroke: '#38bdf8', label: 'FACE' },
  body_prior: { stroke: '#f59e0b', label: 'BODY' },
  manual: { stroke: '#a855f7', label: 'MANUAL' },
};

let sharedPreviewRenderer: IrreversibleMosaicRenderer | null = null;

function getSharedPreviewRenderer(width: number, height: number): IrreversibleMosaicRenderer {
  if (!sharedPreviewRenderer) {
    sharedPreviewRenderer = new IrreversibleMosaicRenderer(width, height);
  } else {
    sharedPreviewRenderer.resize(width, height);
  }
  return sharedPreviewRenderer;
}

export function disposePreviewRenderer(): void {
  if (sharedPreviewRenderer) {
    sharedPreviewRenderer.dispose();
    sharedPreviewRenderer = null;
  }
}

/**
 * Instant (<16ms 60fps) preview renderer for Step 2 dual-scene live tuning.
 * - Normal mode: GPU-renders irreversible mosaic onto an offscreen WebGL2 renderer
 *   and blits to the target `<canvas>` (so the target canvas keeps a 2D context).
 * - Peek mode (`showOriginalWithBoxes: true`): draws the upright original frame
 *   plus clean dashed color-coded detection overlay boxes (`head`/`face`/`body_prior`/`manual`).
 */
export function renderPreviewCanvas(
  canvas: HTMLCanvasElement,
  source: MosaicSourceImage,
  detections: readonly Detection[],
  settings: MosaicSettings,
  options?: PreviewRenderOptions,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  if (isClosedSourceImage(source)) {
    return;
  }

  const w = Math.max(2, canvas.width);
  const h = Math.max(2, canvas.height);
  const rotation: VideoRotation = options?.rotation ?? 0;
  const flip = Boolean(options?.flip);

  if (options?.showOriginalWithBoxes) {
    drawUprightTo2dContext(ctx, source, w, h, rotation, flip);

    // Combine detections with active manual add/exclude overrides for honest Peek verification
    const activeOverrides =
      options.manualOverrides && typeof options.timeSec === 'number'
        ? options.manualOverrides.filter(
            (ov) => options.timeSec! >= ov.startSec && options.timeSec! <= ov.endSec,
          )
        : [];
    const excludes = activeOverrides.filter((ov) => ov.action === 'exclude');
    const adds = activeOverrides.filter((ov) => ov.action === 'add');

    const boxesToDraw: Detection[] = [];
    for (const det of detections) {
      const cx = (det.x1 + det.x2) * 0.5;
      const cy = (det.y1 + det.y2) * 0.5;
      const excluded = excludes.some(
        (ov) =>
          (cx >= ov.box.x1 && cx <= ov.box.x2 && cy >= ov.box.y1 && cy <= ov.box.y2) ||
          boxIoU(det, ov.box) > 0.35,
      );
      if (!excluded) {
        boxesToDraw.push(det);
      }
    }
    for (const ov of adds) {
      boxesToDraw.push({ ...ov.box, conf: 1.0, source: 'manual' });
    }

    ctx.save();
    const lineWidth = Math.max(2, Math.round(Math.min(w, h) * 0.0035));
    const fontSize = Math.max(11, Math.round(Math.min(w, h) * 0.022));
    ctx.lineWidth = lineWidth;
    ctx.setLineDash([lineWidth * 3, lineWidth * 2]);
    ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;

    for (const det of boxesToDraw) {
      const style = DETECTION_OVERLAY_COLORS[det.source];
      const bx = det.x1 * w;
      const by = det.y1 * h;
      const bw = Math.max(2, (det.x2 - det.x1) * w);
      const bh = Math.max(2, (det.y2 - det.y1) * h);

      ctx.strokeStyle = style.stroke;
      ctx.strokeRect(bx, by, bw, bh);

      // Subtle pill label above box
      const text = `${style.label} ${Math.round(det.conf * 100)}%`;
      const metrics = ctx.measureText(text);
      const padX = 5;
      const pillH = fontSize + 6;
      const pillW = metrics.width + padX * 2;
      const pillX = clamp(bx, 2, Math.max(2, w - pillW - 2));
      const pillY = by >= pillH + 2 ? by - pillH - 2 : by + 2;

      ctx.save();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
      ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = style.stroke;
      ctx.fillText(text, pillX + padX, pillY + fontSize + 1);
      ctx.restore();
    }
    ctx.restore();
    return;
  }

  const masks = detectionsToMosaicMasks(
    detections,
    settings,
    options?.manualOverrides,
    options?.timeSec,
  );
  const renderer = options?.renderer ?? getSharedPreviewRenderer(w, h);
  renderer.resize(w, h);
  renderer.render(source, {
    masks,
    settings,
    rotation,
    flip,
    isHdr: options?.isHdr,
  });

  ctx.drawImage(renderer.getCanvas() as CanvasImageSource, 0, 0, w, h);
}
