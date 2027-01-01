import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  Eye,
  Loader2,
  MinusSquare,
  PlusSquare,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  Volume2,
  VolumeX,
  X,
  ZoomIn,
} from 'lucide-react';
import {
  MOSAIC_DEFAULTS,
  TRACKING_CONFIG,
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
  onReanalyzeScenes: (
    sensitivity: MosaicSettings['sensitivity'],
    enableSportsTiling: boolean,
  ) => void;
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
    label: '強め（推奨）',
    sub: '範囲 135%・粗さ 7',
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
    sub: '範囲 120%・粗さ 5',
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
    label: '動きが速い動画',
    sub: '高感度・遠くの人も検出',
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
    label: '塗りつぶし',
    sub: '単色で完全に隠す',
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
  const [drawMode, setDrawMode] = useState<'none' | 'add' | 'exclude'>('none');
  const [draftBox, setDraftBox] = useState<NormalizedBox | null>(null);
  const dragOriginRef = useRef<{ x: number; y: number } | null>(null);
  const isDrawMode = drawMode !== 'none';

  // 60fps preview rendering via WebGL2 / Canvas2D renderer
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

  const activeAddsForScene = useMemo(
    () =>
      manualOverrides.filter(
        (ov) => ov.action === 'add' && scene.timeSec >= ov.startSec && scene.timeSec <= ov.endSec,
      ),
    [manualOverrides, scene.timeSec],
  );

  const activeExcludesForScene = useMemo(
    () =>
      manualOverrides.filter(
        (ov) =>
          ov.action === 'exclude' && scene.timeSec >= ov.startSec && scene.timeSec <= ov.endSec,
      ),
    [manualOverrides, scene.timeSec],
  );

  const detectedCount = scene.detections.length + activeAddsForScene.length;

  const effectiveTileSummary = useMemo(() => {
    if (settings.style === 'solid_mask') {
      return '塗りつぶし';
    }
    const widths: number[] = [];
    for (const d of scene.detections) {
      const w = (d.x2 - d.x1) * meta.displayWidth;
      if (w > 0) widths.push(w);
    }
    for (const ov of activeAddsForScene) {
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
    activeAddsForScene,
    meta.displayWidth,
    meta.displayHeight,
    settings.coarseness,
    settings.sizingMode,
    settings.fixedTilePx,
    settings.style,
  ]);

  const getNormalizedPoint = (
    e: React.PointerEvent<HTMLCanvasElement>,
  ): { x: number; y: number } => {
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
      const mode = drawMode;
      const id = `${mode}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      if (mode === 'exclude') {
        onAddManualOverride({
          id,
          action: 'exclude',
          followTrack: true,
          startSec,
          endSec,
          box: { x1, y1, x2, y2 },
        });
      } else {
        onAddManualOverride({
          id,
          action: 'add',
          startSec,
          endSec,
          box: { x1, y1, x2, y2 },
        });
      }
      setDrawMode('none');
    }
  };

  return (
    <article className="flex flex-col overflow-hidden rounded-xl border border-neutral-200 bg-white dark:border-neutral-800 dark:bg-neutral-900">
      {/* Scene Header */}
      <div className="flex items-center justify-between gap-2 border-b border-neutral-200 px-3 py-1.5 dark:border-neutral-800">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="tabular-nums truncate text-xs font-semibold text-neutral-900 dark:text-neutral-100">
            場面 {scene.slot}（{formatTimeSec(scene.timeSec)}）
          </span>
        </div>

        <button
          type="button"
          onClick={onOpenPicker}
          aria-expanded={isPickerOpen}
          className={`inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded-lg border px-2.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-1 dark:focus-visible:ring-offset-neutral-900 ${
            isPickerOpen
              ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
              : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
          }`}
        >
          <span>変更</span>
          <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Preview Canvas Frame */}
      <div
        className={`relative flex items-center justify-center overflow-hidden bg-neutral-950 ${
          isPortraitVideo
            ? 'h-[230px] sm:h-[310px] lg:h-[370px] xl:h-[410px]'
            : 'aspect-video lg:h-[260px] xl:h-[300px]'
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
            aria-label={`場面${scene.slot}のモザイクプレビュー（${formatTimeSec(scene.timeSec)}）`}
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
                fill={
                  drawMode === 'exclude'
                    ? 'rgba(217, 119, 6, 0.22)'
                    : 'rgba(37, 99, 235, 0.2)'
                }
                stroke={drawMode === 'exclude' ? '#f59e0b' : '#60a5fa'}
                strokeWidth="0.9"
                strokeDasharray="2.5 1.8"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          )}
        </div>

        {/* Peek Mode Badge */}
        {isPeeking && (
          <div className="pointer-events-none absolute left-2 top-2 rounded-md bg-neutral-900 px-2 py-1 text-[11px] font-medium text-white">
            元画像と検出枠を表示中
          </div>
        )}

        {/* Draw Mode Guidance Badge */}
        {drawMode === 'add' && (
          <div className="pointer-events-none absolute left-2 top-2 rounded-md bg-blue-600 px-2.5 py-1 text-[11px] font-medium text-white">
            隠したい場所をドラッグで囲ってください
          </div>
        )}
        {drawMode === 'exclude' && (
          <div className="pointer-events-none absolute left-2 top-2 rounded-md bg-amber-600 px-2.5 py-1 text-[11px] font-medium text-white">
            誤検出を除外する場所をドラッグで囲ってください
          </div>
        )}

        {/* Zoom Button (Top Right) */}
        {!isDrawMode && (
          <button
            type="button"
            onClick={onOpenZoom}
            aria-label={`場面${scene.slot}を拡大表示`}
            className="absolute right-2 top-2 inline-flex h-9 w-9 items-center justify-center rounded-lg bg-neutral-900/80 text-white transition hover:bg-neutral-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            title="拡大して確認"
          >
            <ZoomIn className="h-4 w-4" aria-hidden="true" />
          </button>
        )}

        {/* Updating Spinner Overlay */}
        {isUpdating && (
          <div className="absolute inset-0 flex items-center justify-center bg-neutral-950/70">
            <div className="flex items-center gap-2 rounded-lg bg-neutral-900 px-3 py-2 text-xs font-medium text-white">
              <Loader2 className="h-4 w-4 animate-spin text-blue-400" aria-hidden="true" />
              読み込み中…
            </div>
          </div>
        )}
      </div>

      {/* Action Buttons: Press-and-Hold Original Peek + Manual Box Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-neutral-200 bg-neutral-50 px-2 py-1.5 dark:border-neutral-800 dark:bg-neutral-950">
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
          title="長押ししている間、元画像と検出枠を表示します"
          className={`inline-flex min-h-[44px] flex-1 touch-none select-none items-center justify-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-1 dark:focus-visible:ring-offset-neutral-950 ${
            isPeeking
              ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
              : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
          }`}
        >
          <Eye className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate">元画像を見る</span>
        </button>

        <button
          type="button"
          onClick={() => setDrawMode((prev) => (prev === 'add' ? 'none' : 'add'))}
          aria-pressed={drawMode === 'add'}
          className={`inline-flex min-h-[44px] items-center justify-center gap-1 rounded-lg border px-2.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-1 dark:focus-visible:ring-offset-neutral-950 ${
            drawMode === 'add'
              ? 'border-blue-600 bg-blue-600 text-white hover:bg-blue-700'
              : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
          }`}
        >
          <PlusSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{drawMode === 'add' ? '追加を終了' : '枠を追加'}</span>
        </button>

        <button
          type="button"
          onClick={() => setDrawMode((prev) => (prev === 'exclude' ? 'none' : 'exclude'))}
          aria-pressed={drawMode === 'exclude'}
          className={`inline-flex min-h-[44px] items-center justify-center gap-1 rounded-lg border px-2.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-1 dark:focus-visible:ring-offset-neutral-950 ${
            drawMode === 'exclude'
              ? 'border-amber-600 bg-amber-600 text-white hover:bg-amber-700'
              : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
          }`}
        >
          <MinusSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{drawMode === 'exclude' ? '除外を終了' : '除外枠を追加'}</span>
        </button>
      </div>

      {/* Footer Metadata Line */}
      <div className="flex items-center justify-between gap-2 border-t border-neutral-200 px-3 py-1.5 text-[11px] text-neutral-600 dark:border-neutral-800 dark:text-neutral-400">
        <span className="tabular-nums">
          検出:{' '}
          <strong
            className={
              detectedCount > 0
                ? 'font-semibold text-neutral-900 dark:text-neutral-100'
                : 'font-semibold text-amber-700 dark:text-amber-400'
            }
          >
            {detectedCount}名
          </strong>{' '}
          / {effectiveTileSummary}
        </span>
        <div className="flex items-center gap-1">
          {activeAddsForScene.length > 0 && (
            <span className="rounded border border-neutral-300 bg-neutral-100 px-1.5 py-0.5 text-[10px] font-medium text-neutral-700 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300">
              手動枠 {activeAddsForScene.length}
            </span>
          )}
          {activeExcludesForScene.length > 0 && (
            <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-900 dark:border-amber-900 dark:bg-amber-950/60 dark:text-amber-200">
              除外枠 {activeExcludesForScene.length}
            </span>
          )}
        </div>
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
      aria-label={`場面${scene.slot} 拡大確認`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-neutral-950/90 p-3 sm:p-6"
    >
      <div className="flex w-full max-w-4xl items-center justify-between gap-2 pb-3 text-white">
        <div className="tabular-nums text-sm font-semibold">
          場面 {scene.slot}（{formatTimeSec(scene.timeSec)}）
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="拡大を閉じる"
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg bg-neutral-800 text-white hover:bg-neutral-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>

      <div className="relative flex max-h-[75dvh] w-full max-w-4xl items-center justify-center overflow-hidden rounded-xl bg-black">
        <canvas ref={canvasRef} className="max-h-[75dvh] max-w-full object-contain" />
        {isPeeking && (
          <span className="pointer-events-none absolute left-3 top-3 rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white">
            元画像と検出枠を表示中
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
          className="inline-flex min-h-[48px] touch-none select-none items-center gap-2 rounded-lg border border-neutral-700 bg-neutral-800 px-5 text-sm font-medium text-white hover:bg-neutral-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
        >
          <Eye className="h-4 w-4" aria-hidden="true" />
          長押しで元画像を見る
        </button>
        <button
          type="button"
          onClick={onClose}
          className="min-h-[48px] rounded-lg bg-blue-600 px-5 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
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
    () =>
      computeOutputDimensions(
        meta.displayWidth,
        meta.displayHeight,
        settings.outputResolutionCap,
      ),
    [meta.displayWidth, meta.displayHeight, settings.outputResolutionCap],
  );

  const activeTier = activeInferenceTier ?? capabilities?.recommendedInferenceTier ?? 'wasm-st';
  const processingSubNote = hasPass1Cache
    ? `検出結果を再利用して書き出し・出力 ${outputDims.width}×${outputDims.height}`
    : activeTier === 'webgpu' || capabilities?.webCodecsVideoSupported
      ? `端末内GPU処理・出力 ${outputDims.width}×${outputDims.height}`
      : `端末内処理・出力 ${outputDims.width}×${outputDims.height}`;

  const ctaLabel = hasPass1Cache ? 'この設定で再書き出し' : 'モザイク処理を開始';

  const blocksAcrossHead = coarsenessToBlocksAcrossHead(settings.coarseness);

  const activePickerScene = openPickerSlot === 1 ? scene1 : openPickerSlot === 2 ? scene2 : null;
  const activeZoomScene = zoomSceneSlot === 1 ? scene1 : zoomSceneSlot === 2 ? scene2 : null;

  return (
    <section className="mx-auto w-full max-w-[1360px] px-3 py-3 pb-24 sm:px-5 lg:pb-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-start">
        {/* LEFT COLUMN: Dual-Scene Previews + Filmstrip Picker + Manual Overrides */}
        <div className="flex min-w-0 flex-col gap-3">
          {/* Compact Video Meta Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-neutral-200 bg-white px-3 py-2 text-xs dark:border-neutral-800 dark:bg-neutral-900">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={onBackToUpload}
                className="inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded-lg border border-neutral-300 bg-white px-2.5 font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
              >
                <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                別の動画
              </button>
              <span
                className="truncate font-semibold text-neutral-900 dark:text-neutral-100"
                title={meta.fileName}
              >
                {meta.fileName}
              </span>
            </div>
            <div className="tabular-nums flex flex-wrap items-center gap-2 text-[11px] text-neutral-500 dark:text-neutral-400">
              <span>
                {meta.displayWidth}×{meta.displayHeight}
              </span>
              <span>/</span>
              <span>
                {formatTimeSec(effectiveDurationSec)}
                {settings.trimToMaxDuration && meta.durationSec > 300 ? '（先頭5分）' : ''}
              </span>
              <span>/</span>
              <span>{Math.round(meta.fpsEstimate)}fps</span>
            </div>
          </div>

          {/* Zero-Face Warning Banner */}
          {totalDetectedHeads === 0 && (
            <div
              role="alert"
              className="flex flex-col gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs dark:border-amber-900 dark:bg-amber-950/60 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="flex items-start gap-2">
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-amber-700 dark:text-amber-400"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-semibold text-amber-900 dark:text-amber-200">
                    プレビューの2場面で人物が検出されませんでした
                  </p>
                  <p className="mt-0.5 text-amber-800 dark:text-amber-300">
                    小さく映っている場合や動きが速い場合は「高感度で再検出」を試すか、人が映る場面へ変更してください。
                  </p>
                </div>
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={isRedetectingSports}
                  onClick={onSwitchToSportsMode}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-lg bg-blue-600 px-3 font-medium text-white hover:bg-blue-700 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
                >
                  {isRedetectingSports && (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  )}
                  高感度で再検出
                </button>
                <button
                  type="button"
                  onClick={() => setOpenPickerSlot(1)}
                  className="min-h-[44px] rounded-lg border border-neutral-300 bg-white px-3 font-medium text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
                >
                  別の場面を選ぶ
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

          {/* Added & Excluded Manual Overrides Chip List */}
          {manualOverrides.length > 0 && (
            <div className="rounded-xl border border-neutral-200 bg-white p-3 dark:border-neutral-800 dark:bg-neutral-900">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-1 text-xs">
                <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                  手動枠・除外枠（{manualOverrides.length}件）
                </span>
                <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                  除外枠はカメラが動いても同じ対象を追従して除外します
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {manualOverrides.map((ov, idx) => {
                  const isExclude = ov.action === 'exclude';
                  const isFull =
                    ov.startSec <= 0.05 && ov.endSec >= Math.max(0, effectiveDurationSec - 0.1);
                  return (
                    <div
                      key={ov.id}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${
                        isExclude
                          ? 'border-amber-200 bg-amber-50 dark:border-amber-900 dark:bg-amber-950/60'
                          : 'border-neutral-200 bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-950'
                      }`}
                    >
                      <span
                        className={`font-semibold ${
                          isExclude
                            ? 'text-amber-900 dark:text-amber-200'
                            : 'text-neutral-800 dark:text-neutral-200'
                        }`}
                      >
                        {isExclude
                          ? ov.followTrack
                            ? `除外（追従） #${idx + 1}`
                            : `除外 #${idx + 1}`
                          : `枠 ${idx + 1}`}
                      </span>
                      <span className="tabular-nums text-[11px] text-neutral-600 dark:text-neutral-400">
                        {isExclude && ov.followTrack
                          ? `${formatTimeSec((ov.startSec + ov.endSec) * 0.5)} 付近の対象`
                          : isFull
                            ? '動画全体'
                            : `${formatTimeSec(ov.startSec)}〜${formatTimeSec(ov.endSec)}`}
                      </span>
                      {!isExclude && (
                        <button
                          type="button"
                          onClick={() => onToggleOverrideScope(ov.id, !isFull)}
                          className="rounded border border-neutral-300 bg-white px-2 py-0.5 text-[11px] font-medium text-neutral-700 hover:bg-neutral-100 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
                        >
                          {isFull ? '前後3秒に戻す' : '動画全体に適用'}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onRemoveManualOverride(ov.id)}
                        aria-label={`${isExclude ? '除外枠' : '手動枠'}${idx + 1}を削除`}
                        className="inline-flex h-7 w-7 items-center justify-center rounded text-neutral-500 hover:bg-neutral-200 hover:text-red-600 dark:text-neutral-400 dark:hover:bg-neutral-800 dark:hover:text-red-400"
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
        <aside className="flex flex-col gap-3 rounded-xl border border-neutral-200 bg-white p-3.5 dark:border-neutral-800 dark:bg-neutral-900 lg:sticky lg:top-[64px]">
          {/* 1. Quick Presets */}
          <div>
            <h2 className="mb-1.5 text-xs font-semibold text-neutral-700 dark:text-neutral-300">
              プリセット
            </h2>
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
                    className={`flex min-h-[44px] flex-col items-start justify-center rounded-lg border px-2.5 py-1.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-1 dark:focus-visible:ring-offset-neutral-900 ${
                      active
                        ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                        : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                    }`}
                  >
                    <span className="text-xs font-semibold leading-tight">{preset.label}</span>
                    <span
                      className={`mt-0.5 text-[10px] ${
                        active
                          ? 'text-blue-700/80 dark:text-blue-300'
                          : 'text-neutral-500 dark:text-neutral-400'
                      }`}
                    >
                      {preset.sub}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Two Tactile Sliders */}
          <div className="space-y-2.5 rounded-lg border border-neutral-200 bg-neutral-50 p-3 dark:border-neutral-800 dark:bg-neutral-950">
            {/* Scale Slider */}
            <div>
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor="slider-scale"
                  className="font-semibold text-neutral-800 dark:text-neutral-100"
                >
                  モザイクの大きさ
                </label>
                <span className="tabular-nums font-semibold text-neutral-900 dark:text-neutral-100">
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
                    ? '広め・推奨'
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
              <div className="flex justify-between text-[10px] text-neutral-500 dark:text-neutral-400">
                <span>85%</span>
                <span>135%（推奨）</span>
                <span>200%</span>
              </div>
            </div>

            {/* Coarseness Slider */}
            <div className="pt-1">
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor="slider-coarseness"
                  className="font-semibold text-neutral-800 dark:text-neutral-100"
                >
                  モザイクの粗さ
                </label>
                <span className="tabular-nums font-semibold text-neutral-900 dark:text-neutral-100">
                  {settings.style === 'solid_mask' ? '塗りつぶし中' : `${settings.coarseness}`}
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
                    ? '塗りつぶし中（スライダーを動かすとモザイクに戻ります）'
                    : `粗さ ${settings.coarseness}（頭部の横幅あたり約${blocksAcrossHead.toFixed(1)}マス）`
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
              <div className="flex justify-between text-[10px] text-neutral-500 dark:text-neutral-400">
                <span>1（細かい）</span>
                <span>7（推奨）</span>
                <span>10（粗い）</span>
              </div>
            </div>
          </div>

          {/* 3. Real-time Privacy Strength Indicator */}
          <div
            role="status"
            aria-live="polite"
            className={`rounded-lg border p-2.5 text-xs ${
              privacy.level === 'high'
                ? 'border-green-200 bg-green-50 text-green-800 dark:border-green-900 dark:bg-green-950/60 dark:text-green-200'
                : privacy.level === 'standard'
                  ? 'border-neutral-200 bg-neutral-50 text-neutral-800 dark:border-neutral-700 dark:bg-neutral-950 dark:text-neutral-200'
                  : 'border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/60 dark:text-amber-200'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold">
                {privacy.level === 'high'
                  ? 'モザイク強度: 十分（推奨）'
                  : privacy.level === 'standard'
                    ? 'モザイク強度: 標準'
                    : 'モザイク強度: 弱め（特定される可能性あり）'}
              </span>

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
                  className="inline-flex min-h-[34px] shrink-0 items-center gap-1 rounded-lg border border-amber-300 bg-white px-2.5 text-[11px] font-medium text-amber-900 hover:bg-amber-100 dark:border-amber-800 dark:bg-neutral-900 dark:text-amber-200 dark:hover:bg-neutral-800"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  推奨に戻す
                </button>
              )}
            </div>
            <p className="mt-1 text-[11px] leading-relaxed">{privacy.reason}</p>
          </div>

          {/* 4. Prominent Audio Privacy Toggle */}
          <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-2.5 dark:border-neutral-800 dark:bg-neutral-950">
            <div className="mb-1.5 flex items-center justify-between text-xs font-semibold text-neutral-800 dark:text-neutral-100">
              <span className="inline-flex items-center gap-1.5">
                {settings.keepAudio ? (
                  <Volume2 className="h-3.5 w-3.5 text-neutral-600 dark:text-neutral-400" aria-hidden="true" />
                ) : (
                  <VolumeX className="h-3.5 w-3.5 text-neutral-600 dark:text-neutral-400" aria-hidden="true" />
                )}
                音声の設定
              </span>
              {!meta.hasAudio && (
                <span className="text-[10px] font-normal text-neutral-500">元動画は音声なし</span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5" role="radiogroup" aria-label="音声の設定">
              <button
                type="button"
                role="radio"
                aria-checked={settings.keepAudio}
                disabled={!meta.hasAudio}
                onClick={() => onChangeSettings((prev) => ({ ...prev, keepAudio: true }))}
                className={`min-h-[44px] rounded-lg border px-2 text-xs font-medium transition-colors disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                  settings.keepAudio
                    ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                    : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                }`}
              >
                音声を残す
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={!settings.keepAudio}
                disabled={!meta.hasAudio}
                onClick={() => onChangeSettings((prev) => ({ ...prev, keepAudio: false }))}
                className={`min-h-[44px] rounded-lg border px-2 text-xs font-medium transition-colors disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                  !settings.keepAudio
                    ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                    : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                }`}
              >
                音声を消す
              </button>
            </div>

            {meta.hasAudio && settings.keepAudio && (
              <p className="mt-2 text-[11px] leading-snug text-amber-800 dark:text-amber-300">
                音声を残すと、声や会話から特定される場合があります。
              </p>
            )}
            {meta.hasAudio && !settings.keepAudio && (
              <p className="mt-1.5 text-[11px] text-neutral-600 dark:text-neutral-400">
                書き出すMP4から音声を削除します。
              </p>
            )}
          </div>

          {/* 5. Collapsible 詳細設定 Drawer */}
          <div className="rounded-lg border border-neutral-200 dark:border-neutral-800">
            <button
              type="button"
              onClick={() => setAdvancedOpen((prev) => !prev)}
              aria-expanded={advancedOpen}
              className="flex min-h-[44px] w-full items-center justify-between px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-neutral-200 dark:hover:bg-neutral-800"
            >
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-neutral-500" aria-hidden="true" />
                詳細設定
              </span>
              {advancedOpen ? (
                <ChevronUp className="h-4 w-4 text-neutral-400" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-neutral-400" aria-hidden="true" />
              )}
            </button>

            {advancedOpen && (
              <div className="space-y-3 border-t border-neutral-200 p-3 text-xs dark:border-neutral-800">
                {/* Pre-export Track Review toggle */}
                <label className="flex min-h-[44px] cursor-pointer items-center justify-between gap-2">
                  <div>
                    <div className="font-medium text-neutral-800 dark:text-neutral-100">
                      書き出し前に検出対象を目視確認する
                    </div>
                    <div className="text-[11px] text-neutral-500 dark:text-neutral-400">
                      誤検出した背景や物体を一括除外してから書き出せます
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.reviewTracksBeforeExport ?? true}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      onChangeSettings((prev) => ({
                        ...prev,
                        reviewTracksBeforeExport: checked,
                      }));
                    }}
                    className="h-5 w-5 rounded border-neutral-300 text-blue-600 focus:ring-blue-600"
                  />
                </label>

                {/* False-positive confirmation gate strength */}
                <div>
                  <span className="mb-1 block font-medium text-neutral-800 dark:text-neutral-100">
                    誤検出の除外強度（最小検出回数）
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        { hits: 1, meanConf: 0.0, label: '1回（漏れ優先）' },
                        { hits: 3, meanConf: 0.4, label: '3回（標準）' },
                        { hits: 5, meanConf: 0.5, label: '5回（誤検出抑制）' },
                      ] as const
                    ).map((opt) => {
                      const currentHits =
                        settings.minTrackHits ?? TRACKING_CONFIG.DEFAULT_MIN_TRACK_HITS;
                      const isSelected = currentHits === opt.hits;
                      return (
                        <button
                          key={opt.hits}
                          type="button"
                          onClick={() =>
                            onChangeSettings((prev) => ({
                              ...prev,
                              minTrackHits: opt.hits,
                              minTrackMeanConf: opt.meanConf,
                            }))
                          }
                          className={`min-h-[40px] rounded-lg border px-1.5 text-[11px] font-medium ${
                            isSelected
                              ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                              : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Sports tiling */}
                <label className="flex min-h-[44px] cursor-pointer items-center justify-between gap-2">
                  <div>
                    <div className="font-medium text-neutral-800 dark:text-neutral-100">
                      遠くの人物も細かく検出
                    </div>
                    <div className="text-[11px] text-neutral-500 dark:text-neutral-400">
                      画面を分割して小さく映る人物を拾います
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.enableSportsTiling}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      onChangeSettings((prev) => ({
                        ...prev,
                        enableSportsTiling: checked,
                      }));
                    }}
                    className="h-5 w-5 rounded border-neutral-300 text-blue-600 focus:ring-blue-600"
                  />
                </label>

                {/* Sensitivity */}
                <div>
                  <span className="mb-1 block font-medium text-neutral-800 dark:text-neutral-100">
                    検出感度
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'standard', label: '標準' },
                        { val: 'sports_high', label: '高め' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() =>
                          onChangeSettings((prev) => ({ ...prev, sensitivity: opt.val }))
                        }
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-medium ${
                          settings.sensitivity === opt.val
                            ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                            : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Mosaic style */}
                <div>
                  <span className="mb-1 block font-medium text-neutral-800 dark:text-neutral-100">
                    隠し方
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'irreversible_mosaic', label: 'モザイク' },
                        { val: 'solid_mask', label: '塗りつぶし' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => onChangeSettings((prev) => ({ ...prev, style: opt.val }))}
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-medium ${
                          settings.style === opt.val
                            ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                            : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Sizing Mode */}
                <div>
                  <span className="mb-1 block font-medium text-neutral-800 dark:text-neutral-100">
                    粗さの基準
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { val: 'adaptive', label: '顔サイズに合わせる' },
                        { val: 'fixed', label: '固定サイズ' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() =>
                          onChangeSettings((prev) => ({ ...prev, sizingMode: opt.val }))
                        }
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-medium ${
                          settings.sizingMode === opt.val
                            ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                            : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  {settings.sizingMode === 'fixed' && (
                    <div className="mt-2">
                      <div className="flex justify-between text-[11px]">
                        <label htmlFor="fixed-tile-px">タイル幅</label>
                        <span className="tabular-nums font-semibold">{settings.fixedTilePx}px</span>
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
                  <span className="mb-1 block font-medium text-neutral-800 dark:text-neutral-100">
                    書き出し解像度
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        { val: 'original', label: '元のまま' },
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
                        className={`min-h-[40px] rounded-lg border px-2 text-xs font-medium ${
                          settings.outputResolutionCap === opt.val
                            ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950 dark:text-blue-200'
                            : 'border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700'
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
              className="inline-flex min-h-[52px] w-full items-center justify-center rounded-lg bg-blue-600 px-5 text-sm font-medium text-white transition-colors hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-neutral-900"
            >
              {ctaLabel}
            </button>
            <p className="tabular-nums text-center text-[11px] text-neutral-500 dark:text-neutral-400">
              {processingSubNote}
            </p>
          </div>
        </aside>
      </div>

      {/* Mobile Sticky Thumb-Reachable Bottom CTA Bar */}
      <div className="fixed inset-x-0 bottom-0 z-20 border-t border-neutral-200 bg-white px-3 py-2.5 pb-[max(0.65rem,env(safe-area-inset-bottom))] dark:border-neutral-800 dark:bg-neutral-900 lg:hidden">
        <div className="mx-auto flex max-w-xl flex-col gap-1">
          <button
            type="button"
            onClick={onStartProcessing}
            className="inline-flex min-h-[52px] w-full items-center justify-center rounded-lg bg-blue-600 px-5 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
          >
            {ctaLabel}
          </button>
          <div className="flex items-center justify-between px-1 text-[10px] text-neutral-500 dark:text-neutral-400">
            <span>
              {privacy.level === 'high'
                ? 'モザイク強度: 十分'
                : privacy.level === 'standard'
                  ? 'モザイク強度: 標準'
                  : 'モザイク強度: 弱め'}
            </span>
            <span className="tabular-nums">{processingSubNote}</span>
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
