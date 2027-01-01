import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  Loader2,
  Play,
  PlusSquare,
  RotateCcw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
  Zap,
  ZoomIn,
} from 'lucide-react';
import {
  MOSAIC_DEFAULTS,
  coarsenessToBlocksAcrossHead,
  computeEffectiveTilePx,
} from '../config/constants';
import { evaluatePrivacy } from '../security/privacyEvaluator';
import type {
  CapabilityReport,
  ExecutionProviderTier,
  ExtractedScene,
  FilmstripSample,
  ManualOverride,
  MosaicSettings,
  NormalizedBox,
  OutputResolutionCap,
  VideoMetadataSummary,
} from '../types/domain';
import { computeOutputDimensions } from '../video/capabilities';
import { renderPreviewCanvas } from '../video/mosaicRenderer';
import { FilmstripPicker } from './FilmstripPicker';
import { formatTimeSec, getEffectiveDurationSec } from './uiUtils';

export interface DualSceneTunerProps {
  meta: VideoMetadataSummary;
  scene1: ExtractedScene;
  scene2: ExtractedScene;
  filmstripSamples: FilmstripSample[];
  settings: MosaicSettings;
  manualOverrides: ManualOverride[];
  capabilities: CapabilityReport | null;
  activeInferenceTier: ExecutionProviderTier | null;
  hasPass1Cache: boolean;
  isUpdatingSceneSlot: 1 | 2 | null;
  isRedetectingSports: boolean;
  onChangeSettings: (updater: (prev: MosaicSettings) => MosaicSettings) => void;
  onAddManualOverride: (override: ManualOverride) => void;
  onToggleOverrideScope: (id: string, fullVideo: boolean) => void;
  onRemoveManualOverride: (id: string) => void;
  onChangeSceneTime: (slot: 1 | 2, timeSec: number) => void;
  onAutoReselectScene: (slot: 1 | 2) => void;
  onSwitchToSportsMode: () => void;
  onReanalyzeScenes: (sensitivity: MosaicSettings['sensitivity'], enableSportsTiling: boolean) => void;
  onStartProcessing: () => void;
  onBackToUpload: () => void;
}

interface PresetDef {
  id: string;
  label: string;
  sub: string;
  apply: (prev: MosaicSettings) => MosaicSettings;
  isMatch: (s: MosaicSettings) => boolean;
}

const QUICK_PRESETS: readonly PresetDef[] = [
  {
    id: 'recommended',
    label: 'しっかり隠す (推奨)',
    sub: '範囲135%・粗さLv.7',
    apply: (prev) => ({
      ...prev,
      scalePct: 135,
      coarseness: 7,
      style: 'irreversible_mosaic',
      sizingMode: 'adaptive',
      sensitivity: 'standard',
      enableSportsTiling: false,
    }),
    isMatch: (s) =>
      s.style === 'irreversible_mosaic' &&
      s.scalePct === 135 &&
      s.coarseness === 7 &&
      s.sensitivity === 'standard' &&
      !s.enableSportsTiling,
  },
  {
    id: 'standard',
    label: '標準',
    sub: '範囲120%・粗さLv.5',
    apply: (prev) => ({
      ...prev,
      scalePct: 120,
      coarseness: 5,
      style: 'irreversible_mosaic',
      sizingMode: 'adaptive',
      sensitivity: 'standard',
      enableSportsTiling: false,
    }),
    isMatch: (s) =>
      s.style === 'irreversible_mosaic' &&
      s.scalePct === 120 &&
      s.coarseness === 5 &&
      s.sensitivity === 'standard' &&
      !s.enableSportsTiling,
  },
  {
    id: 'sports',
    label: 'スポーツ・速い動き向け',
    sub: '高感度・遠距離タイリングON',
    apply: (prev) => ({
      ...prev,
      scalePct: 150,
      coarseness: 7,
      style: 'irreversible_mosaic',
      sizingMode: 'adaptive',
      sensitivity: 'sports_high',
      enableSportsTiling: true,
    }),
    isMatch: (s) =>
      s.style === 'irreversible_mosaic' &&
      s.sensitivity === 'sports_high' &&
      s.enableSportsTiling,
  },
  {
    id: 'solid',
    label: '完全塗りつぶし (最大匿名)',
    sub: '復元不能な単色マスク',
    apply: (prev) => ({
      ...prev,
      scalePct: 145,
      coarseness: 8,
      style: 'solid_mask',
      sizingMode: 'adaptive',
    }),
    isMatch: (s) => s.style === 'solid_mask',
  },
];

interface ScenePreviewCardProps {
  scene: ExtractedScene;
  meta: VideoMetadataSummary;
  settings: MosaicSettings;
  manualOverrides: ManualOverride[];
  effectiveDurationSec: number;
  isUpdating: boolean;
  isPickerOpen: boolean;
  isPortraitVideo: boolean;
  onOpenPicker: () => void;
  onAddManualOverride: (override: ManualOverride) => void;
  onOpenZoom: () => void;
}

function ScenePreviewCard({
  scene,
  meta,
  settings,
  manualOverrides,
  effectiveDurationSec,
  isUpdating,
  isPickerOpen,
  isPortraitVideo,
  onOpenPicker,
  onAddManualOverride,
  onOpenZoom,
}: ScenePreviewCardProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isPeeking, setIsPeeking] = useState(false);
  const [isDrawMode, setIsDrawMode] = useState(false);
  const [draftBox, setDraftBox] = useState<NormalizedBox | null>(null);
  const dragOriginRef = useRef<{ x: number; y: number } | null>(null);

  // Instant 60fps preview rendering via WebGL2 / Canvas2D renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== scene.width || canvas.height !== scene.height) {
      canvas.width = scene.width;
      canvas.height = scene.height;
    }

    let cancelled = false;
    const rafId = window.requestAnimationFrame(() => {
      if (cancelled) return;
      // scene.imageBitmap from extractFrameAtTime is already 8-bit sRGB; avoid double HDR tone-mapping
      renderPreviewCanvas(canvas, scene.imageBitmap, scene.detections, settings, {
        rotation: 0,
        isHdr: false,
        showOriginalWithBoxes: isPeeking,
        manualOverrides,
        timeSec: scene.timeSec,
      });
    });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [scene, settings, isPeeking, manualOverrides]);

  const activeOverridesForScene = useMemo(
    () =>
      manualOverrides.filter(
        (ov) => ov.action === 'add' && scene.timeSec >= ov.startSec && scene.timeSec <= ov.endSec,
      ),
    [manualOverrides, scene.timeSec],
  );

  const detectedCount = scene.detections.length + activeOverridesForScene.length;

  const effectiveTileSummary = useMemo(() => {
    if (settings.style === 'solid_mask') {
      return '完全塗りつぶし';
    }
    const widths: number[] = [];
    for (const d of scene.detections) {
      const w = (d.x2 - d.x1) * meta.displayWidth;
      if (w > 0) widths.push(w);
    }
    for (const ov of activeOverridesForScene) {
      const w = (ov.box.x2 - ov.box.x1) * meta.displayWidth;
      if (w > 0) widths.push(w);
    }
    if (widths.length === 0) {
      return '検出なし';
    }
    const maxHeadPx = Math.max(...widths);
    const tilePx = computeEffectiveTilePx(
      maxHeadPx,
      meta.displayHeight,
      settings.coarseness,
      settings.sizingMode,
      settings.fixedTilePx,
    );
    return `タイル目安: ${tilePx}px`;
  }, [
    scene.detections,
    activeOverridesForScene,
    meta.displayWidth,
    meta.displayHeight,
    settings.coarseness,
    settings.sizingMode,
    settings.fixedTilePx,
    settings.style,
  ]);

  const getNormalizedPoint = (e: React.PointerEvent<HTMLCanvasElement>): { x: number; y: number } => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    return { x, y };
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawMode) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = getNormalizedPoint(e);
    dragOriginRef.current = pt;
    setDraftBox({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y });
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawMode || !dragOriginRef.current) return;
    e.preventDefault();
    const pt = getNormalizedPoint(e);
    const origin = dragOriginRef.current;
    setDraftBox({
      x1: Math.min(origin.x, pt.x),
      y1: Math.min(origin.y, pt.y),
      x2: Math.max(origin.x, pt.x),
      y2: Math.max(origin.y, pt.y),
    });
  };

  const finishManualBox = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawMode || !dragOriginRef.current) return;
    e.preventDefault();
    const pt = getNormalizedPoint(e);
    const origin = dragOriginRef.current;
    dragOriginRef.current = null;
    const x1 = Math.min(origin.x, pt.x);
    const y1 = Math.min(origin.y, pt.y);
    const x2 = Math.max(origin.x, pt.x);
    const y2 = Math.max(origin.y, pt.y);
    setDraftBox(null);

    if (x2 - x1 >= 0.02 && y2 - y1 >= 0.02) {
      const startSec = Number(Math.max(0, scene.timeSec - 3).toFixed(2));
      const endSec = Number(Math.min(effectiveDurationSec, scene.timeSec + 3).toFixed(2));
      const id = `manual-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      onAddManualOverride({
        id,
        action: 'add',
        startSec,
        endSec,
        box: { x1, y1, x2, y2 },
      });
      setIsDrawMode(false);
    }
  };

  return (
    <article className="flex flex-col overflow-hidden rounded-2xl border border-slate-200/90 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
      {/* Header Pill + Change Button */}
      <div className="flex items-center justify-between gap-1.5 border-b border-slate-100 px-2.5 py-1.5 dark:border-slate-800/90 sm:px-3">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="truncate text-xs font-bold text-slate-900 dark:text-white">
            シーン{scene.slot}: {scene.label}
          </span>
          <span className="tabular-nums shrink-0 rounded-md bg-slate-100 px-1.5 py-0.5 text-[11px] font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            {formatTimeSec(scene.timeSec)}
          </span>
        </div>

        <button
          type="button"
          onClick={onOpenPicker}
          aria-expanded={isPickerOpen}
          className={`inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded-lg border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
            isPickerOpen
              ? 'border-blue-500 bg-blue-600 text-white'
              : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700'
          }`}
        >
          <span>変更</span>
          <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Preview Canvas Frame */}
      <div
        className={`relative flex items-center justify-center overflow-hidden bg-slate-950 ${
          isPortraitVideo
            ? 'h-[230px] sm:h-[310px] lg:h-[380px] xl:h-[420px]'
            : 'aspect-video lg:h-[270px] xl:h-[310px]'
        }`}
      >
        <div className="relative inline-flex max-h-full max-w-full items-center justify-center">
          <canvas
            ref={canvasRef}
            onClick={() => {
              if (!isDrawMode) {
                onOpenZoom();
              }
            }}
            onPointerDown={handleCanvasPointerDown}
            onPointerMove={handleCanvasPointerMove}
            onPointerUp={finishManualBox}
            onPointerCancel={() => {
              dragOriginRef.current = null;
              setDraftBox(null);
            }}
            className={`block max-h-full max-w-full object-contain ${
              isDrawMode ? 'cursor-crosshair touch-none' : 'cursor-zoom-in touch-manipulation'
            }`}
            aria-label={`シーン${scene.slot}のモザイクプレビュー（${formatTimeSec(scene.timeSec)}）`}
          />

          {/* Draft manual box overlay aligned 1:1 to canvas rect (strict CSP safe SVG) */}
          {draftBox && (
            <svg
              aria-hidden="true"
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              <rect
                x={draftBox.x1 * 100}
                y={draftBox.y1 * 100}
                width={Math.max(0.5, (draftBox.x2 - draftBox.x1) * 100)}
                height={Math.max(0.5, (draftBox.y2 - draftBox.y1) * 100)}
                fill="rgba(168, 85, 247, 0.22)"
                stroke="#c084fc"
                strokeWidth="0.9"
                strokeDasharray="2.5 1.8"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          )}
        </div>

        {/* Peek Mode Badge */}
        {isPeeking && (
          <div className="pointer-events-none absolute left-2 top-2 rounded-lg bg-slate-950/85 px-2 py-1 text-[11px] font-bold text-amber-300 ring-1 ring-amber-400/40">
            元画像＋AI検出枠を表示中
          </div>
        )}

        {/* Draw Mode Guidance Badge */}
        {isDrawMode && (
          <div className="pointer-events-none absolute left-2 top-2 rounded-lg bg-purple-700/90 px-2.5 py-1 text-[11px] font-bold text-white shadow-sm">
            隠したい範囲をドラッグで囲ってください
          </div>
        )}

        {/* Zoom Button (Top Right) */}
        {!isDrawMode && (
          <button
            type="button"
            onClick={onOpenZoom}
            aria-label={`シーン${scene.slot}を拡大表示`}
            className="absolute right-2 top-2 inline-flex h-9 w-9 items-center justify-center rounded-xl bg-slate-950/70 text-white backdrop-blur-xs transition hover:bg-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400"
            title="拡大ルーペで確認"
          >
            <ZoomIn className="h-4 w-4" aria-hidden="true" />
          </button>
        )}

        {/* Updating spinner overlay */}
        {isUpdating && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-950/65 backdrop-blur-xs">
            <div className="flex items-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-xs font-semibold text-white">
              <Loader2 className="h-4 w-4 animate-spin text-blue-400" aria-hidden="true" />
              シーン抽出中…
            </div>
          </div>
        )}
      </div>

      {/* Action Buttons: Press-and-Hold Peek + Manual Box Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-slate-100 bg-slate-50/70 px-2 py-1.5 dark:border-slate-800 dark:bg-slate-950/50">
        <button
          type="button"
          onPointerDown={(e) => {
            e.preventDefault();
            setIsPeeking(true);
          }}
          onPointerUp={() => setIsPeeking(false)}
          onPointerLeave={() => setIsPeeking(false)}
          onPointerCancel={() => setIsPeeking(false)}
          onKeyDown={(e) => {
            if (e.key === ' ' || e.key === 'Enter') {
              e.preventDefault();
              setIsPeeking(true);
            }
          }}
          onKeyUp={(e) => {
            if (e.key === ' ' || e.key === 'Enter') {
              e.preventDefault();
              setIsPeeking(false);
            }
          }}
          onBlur={() => setIsPeeking(false)}
          aria-pressed={isPeeking}
          className={`inline-flex min-h-[44px] flex-1 touch-none select-none items-center justify-center gap-1.5 rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
            isPeeking
              ? 'border-amber-500 bg-amber-500/20 text-amber-900 dark:text-amber-200'
              : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800'
          }`}
        >
          <Eye className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate">長押しで元画像</span>
        </button>

        <button
          type="button"
          onClick={() => setIsDrawMode((prev) => !prev)}
          aria-pressed={isDrawMode}
          className={`inline-flex min-h-[44px] items-center justify-center gap-1 rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-purple-500 ${
            isDrawMode
              ? 'border-purple-500 bg-purple-600 text-white'
              : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800'
          }`}
        >
          <PlusSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{isDrawMode ? '枠追加を終了' : '+ 手動枠を追加'}</span>
        </button>
      </div>

      {/* Footer Metadata Line */}
      <div className="flex items-center justify-between gap-2 border-t border-slate-100 px-3 py-1.5 text-[11px] text-slate-600 dark:border-slate-800/80 dark:text-slate-400">
        <span className="tabular-nums font-medium">
          検出:{' '}
          <strong
            className={
              detectedCount > 0
                ? 'text-emerald-700 dark:text-emerald-400'
                : 'text-amber-600 dark:text-amber-400'
            }
          >
            {detectedCount}名
          </strong>{' '}
          • {effectiveTileSummary}
        </span>
        {activeOverridesForScene.length > 0 && (
          <span className="rounded bg-purple-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-purple-700 dark:text-purple-300">
            手動+{activeOverridesForScene.length}
          </span>
        )}
      </div>
    </article>
  );
}

interface ZoomLoupeModalProps {
  scene: ExtractedScene;
  settings: MosaicSettings;
  manualOverrides: ManualOverride[];
  onClose: () => void;
}

function ZoomLoupeModal({
  scene,
  settings,
  manualOverrides,
  onClose,
}: ZoomLoupeModalProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isPeeking, setIsPeeking] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = scene.width;
    canvas.height = scene.height;
    // scene.imageBitmap from extractFrameAtTime is already 8-bit sRGB; avoid double HDR tone-mapping
    renderPreviewCanvas(canvas, scene.imageBitmap, scene.detections, settings, {
      rotation: 0,
      isHdr: false,
      showOriginalWithBoxes: isPeeking,
      manualOverrides,
      timeSec: scene.timeSec,
    });
  }, [scene, settings, isPeeking, manualOverrides]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`シーン${scene.slot} 拡大確認`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-slate-950/90 p-3 backdrop-blur-sm sm:p-6"
    >
      <div className="flex w-full max-w-4xl items-center justify-between gap-2 pb-3 text-white">
        <div className="text-sm font-bold">
          シーン{scene.slot}: {scene.label} ({formatTimeSec(scene.timeSec)}) — 拡大ルーペ
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="拡大を閉じる"
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl bg-white/10 text-white hover:bg-white/20"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>

      <div className="relative flex max-h-[75dvh] w-full max-w-4xl items-center justify-center overflow-hidden rounded-2xl bg-black">
        <canvas
          ref={canvasRef}
          className="max-h-[75dvh] max-w-full object-contain"
        />
        {isPeeking && (
          <span className="pointer-events-none absolute left-3 top-3 rounded-lg bg-slate-950/85 px-2.5 py-1 text-xs font-bold text-amber-300">
            元画像＋検出枠を表示中
          </span>
        )}
      </div>

      <div className="mt-3 flex items-center gap-3">
        <button
          type="button"
          onPointerDown={(e) => {
            e.preventDefault();
            setIsPeeking(true);
          }}
          onPointerUp={() => setIsPeeking(false)}
          onPointerLeave={() => setIsPeeking(false)}
          onPointerCancel={() => setIsPeeking(false)}
          onKeyDown={(e) => {
            if (e.key === ' ' || e.key === 'Enter') {
              e.preventDefault();
              setIsPeeking(true);
            }
          }}
          onKeyUp={(e) => {
            if (e.key === ' ' || e.key === 'Enter') {
              e.preventDefault();
              setIsPeeking(false);
            }
          }}
          className="inline-flex min-h-[48px] touch-none select-none items-center gap-2 rounded-xl bg-white/15 px-5 text-sm font-semibold text-white hover:bg-white/25"
        >
          <Eye className="h-4 w-4" aria-hidden="true" />
          長押しで元画像を確認
        </button>
        <button
          type="button"
          onClick={onClose}
          className="min-h-[48px] rounded-xl bg-blue-600 px-5 text-sm font-semibold text-white hover:bg-blue-700"
        >
          閉じる
        </button>
      </div>
    </div>
  );
}

export function DualSceneTuner({
  meta,
  scene1,
  scene2,
  filmstripSamples,
  settings,
  manualOverrides,
  capabilities,
  activeInferenceTier,
  hasPass1Cache,
  isUpdatingSceneSlot,
  isRedetectingSports,
  onChangeSettings,
  onAddManualOverride,
  onToggleOverrideScope,
  onRemoveManualOverride,
  onChangeSceneTime,
  onAutoReselectScene,
  onSwitchToSportsMode,
  onReanalyzeScenes,
  onStartProcessing,
  onBackToUpload,
}: DualSceneTunerProps) {
  const [openPickerSlot, setOpenPickerSlot] = useState<1 | 2 | null>(null);
  const [zoomSceneSlot, setZoomSceneSlot] = useState<1 | 2 | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const isPortraitVideo = meta.displayHeight > meta.displayWidth;
  const effectiveDurationSec = getEffectiveDurationSec(meta, settings.trimToMaxDuration);

  // Collect all head widths in display pixels across Scene 1 & Scene 2 for worst-case privacy evaluation
  const sceneHeadWidthsPx = useMemo(() => {
    const widths: number[] = [];
    for (const d of scene1.detections) {
      widths.push((d.x2 - d.x1) * meta.displayWidth);
    }
    for (const d of scene2.detections) {
      widths.push((d.x2 - d.x1) * meta.displayWidth);
    }
    for (const ov of manualOverrides) {
      if (ov.action === 'add') {
        widths.push((ov.box.x2 - ov.box.x1) * meta.displayWidth);
      }
    }
    return widths;
  }, [scene1.detections, scene2.detections, manualOverrides, meta.displayWidth]);

  const totalDetectedHeads =
    scene1.detections.length +
    scene2.detections.length +
    manualOverrides.filter((o) => o.action === 'add').length;

  const privacy = useMemo(
    () => evaluatePrivacy(settings, sceneHeadWidthsPx, meta.displayHeight),
    [settings, sceneHeadWidthsPx, meta.displayHeight],
  );

  const outputDims = useMemo(
    () => computeOutputDimensions(meta.displayWidth, meta.displayHeight, settings.outputResolutionCap),
    [meta.displayWidth, meta.displayHeight, settings.outputResolutionCap],
  );

  const activeTier = activeInferenceTier ?? capabilities?.recommendedInferenceTier ?? 'wasm-st';
  const speedSummary =
    hasPass1Cache
      ? '⚡ AI解析キャッシュ再利用（超高速書き出し）'
      : activeTier === 'webgpu'
        ? `⚡ WebGPU高速処理 • 出力 ${outputDims.width}×${outputDims.height}`
        : capabilities?.webCodecsVideoSupported
          ? `⚡ GPU描画・HWエンコード • 出力 ${outputDims.width}×${outputDims.height}`
          : `⚙️ 互換モード処理 • 出力 ${outputDims.width}×${outputDims.height}`;

  const blocksAcrossHead = coarsenessToBlocksAcrossHead(settings.coarseness);

  const activePickerScene = openPickerSlot === 1 ? scene1 : openPickerSlot === 2 ? scene2 : null;
  const activeZoomScene = zoomSceneSlot === 1 ? scene1 : zoomSceneSlot === 2 ? scene2 : null;

  return (
    <section className="mx-auto w-full max-w-[1400px] px-3 py-3 pb-24 sm:px-4 lg:pb-4">
      <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-[minmax(0,1fr)_370px] lg:items-start">
        {/* LEFT COLUMN: Dual-Scene Previews + Filmstrip Picker + Manual Overrides */}
        <div className="flex min-w-0 flex-col gap-3">
          {/* Compact Video Meta Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-200/80 bg-white/90 px-3 py-2 text-xs dark:border-slate-800 dark:bg-slate-900/80">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={onBackToUpload}
                className="inline-flex min-h-[36px] items-center gap-1 rounded-lg border border-slate-200 px-2.5 font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                別の動画
              </button>
              <span className="truncate font-bold text-slate-900 dark:text-white" title={meta.fileName}>
                {meta.fileName}
              </span>
            </div>
            <div className="tabular-nums flex flex-wrap items-center gap-2 text-[11px] font-medium text-slate-500 dark:text-slate-400">
              <span>
                {meta.displayWidth}×{meta.displayHeight}
              </span>
              <span>•</span>
              <span>
                {formatTimeSec(effectiveDurationSec)}
                {settings.trimToMaxDuration && meta.durationSec > 300 ? ' (先頭5分)' : ''}
              </span>
              <span>•</span>
              <span>{Math.round(meta.fpsEstimate)}fps</span>
            </div>
          </div>

          {/* Zero-Face Warning Banner */}
          {totalDetectedHeads === 0 && (
            <div
              role="alert"
              className="flex flex-col gap-2.5 rounded-2xl border border-amber-500/40 bg-amber-50/95 p-3.5 text-xs dark:border-amber-500/35 dark:bg-amber-950/35 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="flex items-start gap-2">
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-bold text-amber-950 dark:text-amber-200">
                    プレビューの2シーンで頭部・顔が検出されませんでした
                  </p>
                  <p className="mt-0.5 text-amber-800/90 dark:text-amber-300/90">
                    人物が小さく映っている・動きが速い場合は「スポーツ・高感度モード」をお試しいただくか、人が映る場面へ変更してください。
                  </p>
                </div>
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={isRedetectingSports}
                  onClick={onSwitchToSportsMode}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl bg-amber-600 px-3 font-semibold text-white hover:bg-amber-700 disabled:opacity-60"
                >
                  {isRedetectingSports ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  スポーツ・高感度モードに切替
                </button>
                <button
                  type="button"
                  onClick={() => setOpenPickerSlot(1)}
                  className="min-h-[44px] rounded-xl border border-amber-600/35 bg-white px-3 font-semibold text-amber-900 hover:bg-amber-50 dark:border-amber-400/30 dark:bg-slate-900 dark:text-amber-200"
                >
                  別のシーンを選ぶ
                </button>
              </div>
            </div>
          )}

          {/* Dual Scene Preview Cards (Adaptive on Mobile, Side-by-Side on Desktop) */}
          <div
            className={`grid gap-2.5 sm:gap-3 ${
              isPortraitVideo ? 'grid-cols-2' : 'grid-cols-1 lg:grid-cols-2'
            }`}
          >
            <ScenePreviewCard
              scene={scene1}
              meta={meta}
              settings={settings}
              manualOverrides={manualOverrides}
              effectiveDurationSec={effectiveDurationSec}
              isUpdating={isUpdatingSceneSlot === 1 || isRedetectingSports}
              isPickerOpen={openPickerSlot === 1}
              isPortraitVideo={isPortraitVideo}
              onOpenPicker={() => setOpenPickerSlot((prev) => (prev === 1 ? null : 1))}
              onAddManualOverride={onAddManualOverride}
              onOpenZoom={() => setZoomSceneSlot(1)}
            />
            <ScenePreviewCard
              scene={scene2}
              meta={meta}
              settings={settings}
              manualOverrides={manualOverrides}
              effectiveDurationSec={effectiveDurationSec}
              isUpdating={isUpdatingSceneSlot === 2 || isRedetectingSports}
              isPickerOpen={openPickerSlot === 2}
              isPortraitVideo={isPortraitVideo}
              onOpenPicker={() => setOpenPickerSlot((prev) => (prev === 2 ? null : 2))}
              onAddManualOverride={onAddManualOverride}
              onOpenZoom={() => setZoomSceneSlot(2)}
            />
          </div>

          {/* Inline Filmstrip Picker (Desktop) / Bottom Drawer (Mobile) */}
          {openPickerSlot !== null && activePickerScene && (
            <FilmstripPicker
              slot={openPickerSlot}
              currentTimeSec={activePickerScene.timeSec}
              durationSec={effectiveDurationSec}
              samples={filmstripSamples}
              isExtracting={isUpdatingSceneSlot === openPickerSlot}
              onSelectTime={(t) => onChangeSceneTime(openPickerSlot, t)}
              onAutoReselect={() => onAutoReselectScene(openPickerSlot)}
              onClose={() => setOpenPickerSlot(null)}
            />
          )}

          {/* Added Manual Overrides Chip List */}
          {manualOverrides.length > 0 && (
            <div className="rounded-2xl border border-purple-500/30 bg-purple-50/70 p-3 dark:border-purple-500/25 dark:bg-purple-950/25">
              <div className="mb-2 flex items-center justify-between text-xs font-bold text-purple-900 dark:text-purple-200">
                <span>手動追加モザイク枠（{manualOverrides.length}件）</span>
                <span className="text-[11px] font-normal text-purple-700 dark:text-purple-300">
                  範囲を「前後3秒」または「動画全体」から選べます
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {manualOverrides.map((ov, idx) => {
                  const isFull =
                    ov.startSec <= 0.05 && ov.endSec >= Math.max(0, effectiveDurationSec - 0.1);
                  return (
                    <div
                      key={ov.id}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-purple-500/30 bg-white px-2.5 py-1 text-xs dark:bg-slate-900"
                    >
                      <span className="font-semibold text-purple-700 dark:text-purple-300">
                        枠#{idx + 1}
                      </span>
                      <span className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                        {isFull
                          ? '動画全体'
                          : `${formatTimeSec(ov.startSec)}〜${formatTimeSec(ov.endSec)}`}
                      </span>
                      <button
                        type="button"
                        onClick={() => onToggleOverrideScope(ov.id, !isFull)}
                        className="rounded-md bg-purple-500/10 px-1.5 py-0.5 text-[11px] font-semibold text-purple-700 hover:bg-purple-500/20 dark:text-purple-300"
                      >
                        {isFull ? '前後3秒に戻す' : '動画全体に適用'}
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemoveManualOverride(ov.id)}
                        aria-label={`手動枠${idx + 1}を削除`}
                        className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-slate-400 hover:bg-rose-500/10 hover:text-rose-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN (Desktop Zero-Scroll Control Dock) / BOTTOM CONTROLS (Mobile) */}
        <aside className="flex flex-col gap-3 rounded-2xl border border-slate-200/90 bg-white p-3.5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:sticky lg:top-[64px]">
          {/* 1. Quick 1-Tap Presets */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                ワンタップ・プリセット
              </h2>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {QUICK_PRESETS.map((preset) => {
                const active = preset.isMatch(settings);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      const next = preset.apply(settings);
                      onChangeSettings(() => next);
                      if (
                        preset.id === 'sports' ||
                        next.sensitivity !== settings.sensitivity ||
                        next.enableSportsTiling !== settings.enableSportsTiling
                      ) {
                        onReanalyzeScenes(next.sensitivity, next.enableSportsTiling);
                      }
                    }}
                    aria-pressed={active}
                    className={`flex min-h-[44px] flex-col items-start justify-center rounded-xl border px-2.5 py-1.5 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                      active
                        ? 'border-blue-500 bg-blue-600/10 text-blue-700 ring-1 ring-blue-500/30 dark:text-blue-300'
                        : 'border-slate-200 bg-slate-50/70 text-slate-700 hover:border-slate-300 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950/50 dark:text-slate-200 dark:hover:bg-slate-800/80'
                    }`}
                  >
                    <span className="text-xs font-bold leading-tight">{preset.label}</span>
                    <span className="mt-0.5 text-[10px] text-slate-500 dark:text-slate-400">
                      {preset.sub}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Two Tactile Sliders */}
          <div className="space-y-2.5 rounded-xl border border-slate-100 bg-slate-50/80 p-3 dark:border-slate-800/80 dark:bg-slate-950/50">
            {/* Scale Slider */}
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="slider-scale" className="font-bold text-slate-800 dark:text-slate-100">
                  モザイクの大きさ（範囲）
                </label>
                <span className="tabular-nums rounded-md bg-blue-600/10 px-2 py-0.5 font-bold text-blue-700 dark:text-blue-300">
                  {settings.scalePct}%
                </span>
              </div>
              <input
                id="slider-scale"
                type="range"
                min={MOSAIC_DEFAULTS.MIN_SCALE_PCT}
                max={MOSAIC_DEFAULTS.MAX_SCALE_PCT}
                step={5}
                value={settings.scalePct}
                aria-valuetext={`${settings.scalePct}%（${
                  settings.scalePct >= 135
                    ? '広め・安心'
                    : settings.scalePct >= 115
                      ? '標準'
                      : '狭め'
                }）`}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  onChangeSettings((prev) => ({ ...prev, scalePct: val }));
                }}
                className="mosaic-slider w-full"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>85% (タイト)</span>
                <span>135% (推奨)</span>
                <span>200% (広範囲)</span>
              </div>
            </div>

            {/* Coarseness Slider */}
            <div className="pt-1">
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor="slider-coarseness"
                  className="font-bold text-slate-800 dark:text-slate-100"
                >
                  モザイクの粗さ（タイル）
                </label>
                <span className="tabular-nums rounded-md bg-blue-600/10 px-2 py-0.5 font-bold text-blue-700 dark:text-blue-300">
                  {settings.style === 'solid_mask' ? '塗りつぶし中' : `Lv.${settings.coarseness}`}
                </span>
              </div>
              <input
                id="slider-coarseness"
                type="range"
                min={MOSAIC_DEFAULTS.MIN_COARSENESS}
                max={MOSAIC_DEFAULTS.MAX_COARSENESS}
                step={1}
                value={settings.coarseness}
                aria-valuetext={
                  settings.style === 'solid_mask'
                    ? '完全塗りつぶしモード中（スライダー操作でモザイクに切替）'
                    : `レベル${settings.coarseness}（頭部横幅あたり約${blocksAcrossHead.toFixed(1)}ブロック）`
                }
                onChange={(e) => {
                  const val = Number(e.target.value);
                  onChangeSettings((prev) => ({
                    ...prev,
                    coarseness: val,
                    style: 'irreversible_mosaic',
                  }));
                }}
                className="mosaic-slider w-full"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>Lv.1 (細かめ)</span>
                <span>Lv.7 (推奨)</span>
                <span>Lv.10 (極粗)</span>
              </div>
            </div>
          </div>

          {/* 3. Real-time Privacy Strength Indicator */}
          <div
            role="status"
            aria-live="polite"
            className={`rounded-xl border p-2.5 text-xs ${
              privacy.level === 'high'
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-900 dark:text-emerald-200'
                : privacy.level === 'standard'
                  ? 'border-sky-500/35 bg-sky-500/10 text-sky-900 dark:text-sky-200'
                  : 'border-amber-500/45 bg-amber-500/15 text-amber-950 dark:text-amber-200'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-bold">
                {privacy.level === 'high' ? (
                  <>
                    <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                    <span>🛡️ 匿名性: 高い（推奨）</span>
                  </>
                ) : privacy.level === 'standard' ? (
                  <>
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-sky-600 dark:text-sky-400" aria-hidden="true" />
                    <span>✅ 匿名性: 標準</span>
                  </>
                ) : (
                  <>
                    <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                    <span>⚠️ 匿名性: 低い（注意）</span>
                  </>
                )}
              </div>

              {privacy.level === 'low' && (
                <button
                  type="button"
                  onClick={() =>
                    onChangeSettings((prev) => ({
                      ...prev,
                      scalePct: MOSAIC_DEFAULTS.DEFAULT_SCALE_PCT,
                      coarseness: MOSAIC_DEFAULTS.DEFAULT_COARSENESS,
                      sizingMode: 'adaptive',
                    }))
                  }
                  className="inline-flex min-h-[34px] shrink-0 items-center gap-1 rounded-lg bg-amber-600 px-2.5 text-[11px] font-bold text-white hover:bg-amber-700"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  推奨に戻す
                </button>
              )}
            </div>
            <p className="mt-1 text-[11px] leading-relaxed opacity-90">{privacy.reason}</p>
          </div>

          {/* 4. Prominent Audio Privacy Toggle (ALWAYS visible in Step 2!) */}
          <div className="rounded-xl border border-slate-200 bg-slate-50/80 p-2.5 dark:border-slate-800 dark:bg-slate-950/60">
            <div className="mb-1.5 flex items-center justify-between text-xs font-bold text-slate-800 dark:text-slate-100">
              <span className="inline-flex items-center gap-1.5">
                {settings.keepAudio ? (
                  <Volume2 className="h-3.5 w-3.5 text-blue-500" aria-hidden="true" />
                ) : (
                  <VolumeX className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                )}
                音声のプライバシー設定
              </span>
              {!meta.hasAudio && (
                <span className="text-[10px] font-normal text-slate-500">元動画は音声なし</span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5" role="radiogroup" aria-label="音声の保持または削除">
              <button
                type="button"
                role="radio"
                aria-checked={settings.keepAudio}
                disabled={!meta.hasAudio}
                onClick={() => onChangeSettings((prev) => ({ ...prev, keepAudio: true }))}
                className={`min-h-[44px] rounded-xl border px-2 text-xs font-semibold transition-colors disabled:opacity-50 ${
                  settings.keepAudio
                    ? 'border-blue-500 bg-blue-600 text-white'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300'
                }`}
              >
                音声を保持する
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={!settings.keepAudio}
                disabled={!meta.hasAudio}
                onClick={() => onChangeSettings((prev) => ({ ...prev, keepAudio: false }))}
                className={`min-h-[44px] rounded-xl border px-2 text-xs font-semibold transition-colors disabled:opacity-50 ${
                  !settings.keepAudio
                    ? 'border-emerald-600 bg-emerald-600 text-white'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300'
                }`}
              >
                音声を削除（完全匿名）
              </button>
            </div>

            {meta.hasAudio && settings.keepAudio && (
              <p className="mt-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[11px] leading-snug font-medium text-amber-800 dark:text-amber-300">
                ※ 元音声はそのまま残ります（声や会話から個人が特定される可能性があります）
              </p>
            )}
            {meta.hasAudio && !settings.keepAudio && (
              <p className="mt-1.5 text-[11px] text-emerald-700 dark:text-emerald-400">
                ✓ 出力MP4から音声トラックを完全に除去します。
              </p>
            )}
          </div>

          {/* 5. Collapsible 詳細設定 Drawer */}
          <div className="rounded-xl border border-slate-200/90 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setAdvancedOpen((prev) => !prev)}
              aria-expanded={advancedOpen}
              className="flex min-h-[44px] w-full items-center justify-between px-3 text-xs font-semibold text-slate-700 hover:bg-slate-50 dark:text-slate-200 dark:hover:bg-slate-800/60"
            >
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                詳細設定（スポーツ・解像度・方式）
              </span>
              {advancedOpen ? (
                <ChevronUp className="h-4 w-4 text-slate-400" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" aria-hidden="true" />
              )}
            </button>

            {advancedOpen && (
              <div className="space-y-3 border-t border-slate-200/80 p-3 text-xs dark:border-slate-800">
                {/* Sports tiling */}
                <label className="flex min-h-[44px] cursor-pointer items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-slate-800 dark:text-slate-100">
                      スポーツ・遠距離タイリング
                    </div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400">
                      小さく映る頭部を2×2分割で高精度検出
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.enableSportsTiling}
                    onChange={(e) =>
                      onChangeSettings((prev) => ({
                        ...prev,
                        enableSportsTiling: e.target.checked,
                      }))
                    }
                    className="h-5 w-5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                  />
                </label>

                {/* Sensitivity */}
                <div>
                  <span className="mb-1 block font-semibold text-slate-800 dark:text-slate-100">
                    検出感度
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'standard', label: '標準（バランス）' },
                        { val: 'sports_high', label: '高感度（スポーツ）' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() =>
                          onChangeSettings((prev) => ({ ...prev, sensitivity: opt.val }))
                        }
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-semibold ${
                          settings.sensitivity === opt.val
                            ? 'border-blue-500 bg-blue-600/15 text-blue-700 dark:text-blue-300'
                            : 'border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Mosaic style */}
                <div>
                  <span className="mb-1 block font-semibold text-slate-800 dark:text-slate-100">
                    モザイク方式
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'irreversible_mosaic', label: '不可逆モザイク' },
                        { val: 'solid_mask', label: '完全塗りつぶし' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => onChangeSettings((prev) => ({ ...prev, style: opt.val }))}
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-semibold ${
                          settings.style === opt.val
                            ? 'border-blue-500 bg-blue-600/15 text-blue-700 dark:text-blue-300'
                            : 'border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Sizing Mode */}
                <div>
                  <span className="mb-1 block font-semibold text-slate-800 dark:text-slate-100">
                    タイル計算方式
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'adaptive', label: '頭部連動 (推奨)' },
                        { val: 'fixed', label: '固定ピクセル' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() =>
                          onChangeSettings((prev) => ({ ...prev, sizingMode: opt.val }))
                        }
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-semibold ${
                          settings.sizingMode === opt.val
                            ? 'border-blue-500 bg-blue-600/15 text-blue-700 dark:text-blue-300'
                            : 'border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  {settings.sizingMode === 'fixed' && (
                    <div className="mt-2">
                      <div className="flex justify-between text-[11px]">
                        <label htmlFor="fixed-tile-px">固定タイル幅</label>
                        <span className="tabular-nums font-bold">{settings.fixedTilePx}px</span>
                      </div>
                      <input
                        id="fixed-tile-px"
                        type="range"
                        min={12}
                        max={96}
                        step={2}
                        value={settings.fixedTilePx}
                        aria-valuetext={`${settings.fixedTilePx}ピクセル`}
                        onChange={(e) => {
                          const px = Number(e.target.value);
                          onChangeSettings((prev) => ({ ...prev, fixedTilePx: px }));
                        }}
                        className="mosaic-slider w-full"
                      />
                    </div>
                  )}
                </div>

                {/* Output Resolution Cap */}
                <div>
                  <span className="mb-1 block font-semibold text-slate-800 dark:text-slate-100">
                    出力解像度上限
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        { val: 'original', label: '元解像度' },
                        { val: '1080p', label: '1080p' },
                        { val: '720p', label: '720p' },
                      ] as ReadonlyArray<{ val: OutputResolutionCap; label: string }>
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() =>
                          onChangeSettings((prev) => ({ ...prev, outputResolutionCap: opt.val }))
                        }
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-semibold ${
                          settings.outputResolutionCap === opt.val
                            ? 'border-blue-500 bg-blue-600/15 text-blue-700 dark:text-blue-300'
                            : 'border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* 6. Desktop Primary CTA */}
          <div className="hidden flex-col gap-1.5 pt-0.5 lg:flex">
            <button
              type="button"
              onClick={onStartProcessing}
              className="inline-flex min-h-[52px] w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-blue-600 to-indigo-600 px-5 text-sm font-bold text-white shadow-lg shadow-blue-600/25 transition-all hover:from-blue-700 hover:to-indigo-700 active:scale-[0.99] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-slate-900"
            >
              <Play className="h-4 w-4 fill-current" aria-hidden="true" />
              この設定でモザイク処理を開始
            </button>
            <p className="flex items-center justify-center gap-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
              <Zap className="h-3 w-3 text-blue-500" aria-hidden="true" />
              <span>{speedSummary}</span>
            </p>
          </div>
        </aside>
      </div>

      {/* Mobile Sticky Thumb-Reachable Bottom CTA Bar */}
      <div className="fixed inset-x-0 bottom-0 z-20 border-t border-slate-200/90 bg-white/95 px-3 py-2.5 pb-[max(0.65rem,env(safe-area-inset-bottom))] shadow-[0_-8px_24px_rgba(15,23,42,0.12)] backdrop-blur-md dark:border-slate-800 dark:bg-[#0B0F17]/95 lg:hidden">
        <div className="mx-auto flex max-w-xl flex-col gap-1">
          <button
            type="button"
            onClick={onStartProcessing}
            className="inline-flex min-h-[52px] w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-blue-600 to-indigo-600 px-5 text-sm font-bold text-white shadow-md shadow-blue-600/25 active:scale-[0.99] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
            この設定でモザイク処理を開始
          </button>
          <div className="flex items-center justify-between px-1 text-[10px] font-medium text-slate-500 dark:text-slate-400">
            <span className="inline-flex items-center gap-1">
              <Shield className="h-3 w-3 text-emerald-500" aria-hidden="true" />
              {privacy.level === 'high'
                ? '匿名性: 高い'
                : privacy.level === 'standard'
                  ? '匿名性: 標準'
                  : '匿名性: 低い'}
            </span>
            <span>{speedSummary}</span>
          </div>
        </div>
      </div>

      {/* Zoom Loupe Modal */}
      {activeZoomScene && (
        <ZoomLoupeModal
          scene={activeZoomScene}
          settings={settings}
          manualOverrides={manualOverrides}
          onClose={() => setZoomSceneSlot(null)}
        />
      )}
    </section>
  );
}
