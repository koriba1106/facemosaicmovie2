import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Lock,
  Moon,
  ShieldCheck,
  Sun,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import type { AppStep, CapabilityReport, ExecutionProviderTier } from '../types/domain';

export interface HeaderBarProps {
  step: AppStep;
  capabilities: CapabilityReport | null;
  activeInferenceTier: ExecutionProviderTier | null;
  isDark: boolean;
  onToggleTheme: () => void;
  onPanicClear: () => Promise<void> | void;
  isProcessing: boolean;
}

function getStepNumber(step: AppStep): 1 | 2 | 3 | 4 {
  switch (step) {
    case 'IDLE':
    case 'VALIDATING':
    case 'DURATION_GUARD':
    case 'EXTRACTING_SCENES':
      return 1;
    case 'TUNING':
      return 2;
    case 'PROCESSING':
      return 3;
    case 'REVIEW_UNCERTAIN':
    case 'COMPLETED':
      return 4;
  }
}

const STEP_LABELS: ReadonlyArray<{ num: 1 | 2 | 3 | 4; badge: string; label: string }> = [
  { num: 1, badge: '①', label: '選ぶ' },
  { num: 2, badge: '②', label: '2シーン調整' },
  { num: 3, badge: '③', label: '処理' },
  { num: 4, badge: '④', label: '保存' },
];

function formatInferenceTierLabel(tier: ExecutionProviderTier): string {
  switch (tier) {
    case 'webgpu':
      return 'WebGPU (GPU高速推論)';
    case 'wasm-mt':
      return 'WASM マルチスレッド (COI有効)';
    case 'wasm-st':
      return 'WASM シングルスレッド (互換)';
  }
}

export function HeaderBar({
  step,
  capabilities,
  activeInferenceTier,
  isDark,
  onToggleTheme,
  onPanicClear,
  isProcessing,
}: HeaderBarProps) {
  const [gpuPopoverOpen, setGpuPopoverOpen] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  const gpuPopoverRef = useRef<HTMLDivElement | null>(null);
  const clearPopoverRef = useRef<HTMLDivElement | null>(null);

  const activeStepNum = getStepNumber(step);
  const effectiveTier = activeInferenceTier ?? capabilities?.recommendedInferenceTier ?? 'wasm-st';
  const isGpuAccelerated = Boolean(
    effectiveTier === 'webgpu' ||
      (capabilities?.webGl2Supported && capabilities?.webCodecsVideoSupported),
  );

  useEffect(() => {
    const handlePointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (gpuPopoverOpen && gpuPopoverRef.current && target && !gpuPopoverRef.current.contains(target)) {
        setGpuPopoverOpen(false);
      }
      if (
        confirmClearOpen &&
        clearPopoverRef.current &&
        target &&
        !clearPopoverRef.current.contains(target)
      ) {
        setConfirmClearOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setGpuPopoverOpen(false);
        setConfirmClearOpen(false);
      }
    };
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [gpuPopoverOpen, confirmClearOpen]);

  const handleConfirmClear = async () => {
    setIsClearing(true);
    try {
      await onPanicClear();
      setConfirmClearOpen(false);
    } finally {
      setIsClearing(false);
    }
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md dark:border-slate-800/90 dark:bg-[#0B0F17]/90">
      <div className="mx-auto flex max-w-[1400px] items-center justify-between gap-2 px-3 py-1.5 sm:px-4">
        {/* Left: Brand + Privacy Pill */}
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex items-center gap-2">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-sm shadow-blue-600/25">
              <ShieldCheck className="h-5 w-5" aria-hidden="true" />
            </div>
            <div className="leading-tight">
              <div className="flex items-center gap-1.5">
                <span className="text-base font-bold tracking-tight text-slate-900 dark:text-white">
                  FaceMosaic
                </span>
                <span className="hidden items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300 md:inline-flex">
                  <Lock className="h-3 w-3" aria-hidden="true" />
                  端末内完結
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-500 dark:text-slate-400 xl:block">
                完全ローカルAI自動追尾モザイク
              </p>
            </div>
          </div>
        </div>

        {/* Center: Compact 4-Step Progress Pill */}
        <nav
          aria-label="処理ステップ"
          className="hidden items-center rounded-full border border-slate-200 bg-slate-100/80 px-2 py-1 dark:border-slate-800 dark:bg-slate-900/80 lg:flex"
        >
          <ol className="flex items-center gap-1 text-xs font-medium">
            {STEP_LABELS.map((item, idx) => {
              const isCurrent = item.num === activeStepNum;
              const isDone = item.num < activeStepNum;
              return (
                <li key={item.num} className="flex items-center gap-1">
                  <span
                    aria-current={isCurrent ? 'step' : undefined}
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 transition-colors ${
                      isCurrent
                        ? 'bg-blue-600 font-semibold text-white shadow-xs'
                        : isDone
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : 'text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    {isDone ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    ) : (
                      <span>{item.badge}</span>
                    )}
                    <span>{item.label}</span>
                  </span>
                  {idx < STEP_LABELS.length - 1 && (
                    <span className="text-slate-300 dark:text-slate-700" aria-hidden="true">
                      →
                    </span>
                  )}
                </li>
              );
            })}
          </ol>
        </nav>

        {/* Right: GPU Pill + Theme Toggle + Panic Clear */}
        <div className="flex items-center gap-1.5">
          {/* GPU Acceleration Status Pill */}
          <div className="relative" ref={gpuPopoverRef}>
            <button
              type="button"
              onClick={() => {
                setGpuPopoverOpen((prev) => !prev);
                setConfirmClearOpen(false);
              }}
              aria-expanded={gpuPopoverOpen}
              aria-haspopup="dialog"
              className={`inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#0B0F17] ${
                isGpuAccelerated
                  ? 'border-blue-500/30 bg-blue-500/10 text-blue-700 hover:bg-blue-500/15 dark:text-blue-300'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-800 hover:bg-amber-500/15 dark:text-amber-300'
              }`}
              title="GPU・ブラウザ高速化の詳細を表示"
            >
              {isGpuAccelerated ? (
                <Zap className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <Cpu className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">
                {isGpuAccelerated ? 'GPU高速: ON' : '互換モード (CPU)'}
              </span>
              <span className="sm:hidden">{isGpuAccelerated ? 'GPU' : 'CPU'}</span>
            </button>

            {gpuPopoverOpen && (
              <div
                role="dialog"
                aria-label="処理エンジン・GPU高速化の詳細"
                className="absolute right-0 mt-2 w-80 max-w-[calc(100vw-1.5rem)] rounded-2xl border border-slate-200 bg-white p-4 shadow-xl dark:border-slate-700 dark:bg-slate-900"
              >
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-bold text-slate-900 dark:text-white">
                    端末内エンジン状態
                  </h2>
                  <button
                    type="button"
                    onClick={() => setGpuPopoverOpen(false)}
                    aria-label="閉じる"
                    className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                <dl className="space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/70">
                    <dt className="text-slate-600 dark:text-slate-300">AI推論ティア</dt>
                    <dd className="font-semibold text-slate-900 dark:text-white">
                      {formatInferenceTierLabel(effectiveTier)}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2 px-1">
                    <dt className="text-slate-600 dark:text-slate-400">WebGPU</dt>
                    <dd className="font-medium text-slate-900 dark:text-slate-100">
                      {capabilities?.webGpuSupported
                        ? `有効 (${capabilities.webGpuAdapterName ?? 'GPU'})`
                        : '非対応 (WASMで動作)'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2 px-1">
                    <dt className="text-slate-600 dark:text-slate-400">WebGL2 モザイク描画</dt>
                    <dd className="font-medium text-slate-900 dark:text-slate-100">
                      {capabilities?.webGl2Supported ? '有効 (GPUシェーダ)' : 'Canvas2D互換'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2 px-1">
                    <dt className="text-slate-600 dark:text-slate-400">WebCodecs H.264</dt>
                    <dd className="font-medium text-slate-900 dark:text-slate-100">
                      {capabilities?.webCodecsVideoSupported ? '有効 (高速エンコード)' : '互換フォールバック'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2 px-1">
                    <dt className="text-slate-600 dark:text-slate-400">Cross-Origin Isolation</dt>
                    <dd className="font-medium text-slate-900 dark:text-slate-100">
                      {capabilities?.crossOriginIsolated ? '有効 (マルチスレッド可)' : '未有効 (シングル)'}
                    </dd>
                  </div>
                </dl>

                <p className="mt-3 rounded-lg bg-emerald-500/10 p-2 text-[11px] leading-relaxed text-emerald-800 dark:text-emerald-300">
                  🔒 すべてのAI解析・モザイク描画・MP4書き出しはあなたの端末内のみで完結し、外部サーバーへ送信されることはありません。
                </p>
              </div>
            )}
          </div>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isDark ? 'ライトモードに切り替え' : 'ダークモードに切り替え'}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 dark:focus-visible:ring-offset-[#0B0F17]"
          >
            {isDark ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
          </button>

          {/* Panic One-Click Temporary Data Wipe */}
          <div className="relative" ref={clearPopoverRef}>
            <button
              type="button"
              onClick={() => {
                setConfirmClearOpen((prev) => !prev);
                setGpuPopoverOpen(false);
              }}
              aria-expanded={confirmClearOpen}
              aria-haspopup="dialog"
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-2.5 text-xs font-semibold text-rose-700 transition-colors hover:bg-rose-500/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 focus-visible:ring-offset-2 dark:text-rose-300 dark:focus-visible:ring-offset-[#0B0F17]"
              title="端末内の一時データ・チェックポイントを即時消去"
            >
              <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">一時データ消去</span>
            </button>

            {confirmClearOpen && (
              <div
                role="dialog"
                aria-label="一時データの即時消去を確認"
                className="absolute right-0 mt-2 w-72 max-w-[calc(100vw-1.5rem)] rounded-2xl border border-rose-200 bg-white p-4 shadow-xl dark:border-rose-900/70 dark:bg-slate-900"
              >
                <p className="text-sm font-bold text-slate-900 dark:text-white">
                  一時データをすべて消去しますか？
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  {isProcessing
                    ? '実行中の処理を即座に中断し、ブラウザ内（OPFS・チェックポイント・メモリ）の作業データを完全に削除します。'
                    : 'ブラウザ内（OPFS・チェックポイント・プレビュー）に残る一時データを完全に削除し、初期画面へ戻ります。'}
                </p>
                <div className="mt-3 flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmClearOpen(false)}
                    className="min-h-[44px] rounded-xl border border-slate-200 px-3 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                  >
                    キャンセル
                  </button>
                  <button
                    type="button"
                    disabled={isClearing}
                    onClick={() => void handleConfirmClear()}
                    className="min-h-[44px] rounded-xl bg-rose-600 px-3.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-60"
                  >
                    {isClearing ? '消去中…' : '今すぐ消去'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Mobile compact 4-step strip */}
      <div className="border-t border-slate-200/70 bg-slate-50/80 px-3 py-1.5 dark:border-slate-800/70 dark:bg-slate-950/60 lg:hidden">
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <ol className="flex items-center gap-1 font-medium">
            {STEP_LABELS.map((item) => {
              const isCurrent = item.num === activeStepNum;
              const isDone = item.num < activeStepNum;
              return (
                <li
                  key={item.num}
                  aria-current={isCurrent ? 'step' : undefined}
                  className={`rounded-full px-2 py-0.5 ${
                    isCurrent
                      ? 'bg-blue-600 font-semibold text-white'
                      : isDone
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {item.badge}
                  {item.label}
                </li>
              );
            })}
          </ol>
          <span className="inline-flex shrink-0 items-center gap-1 font-semibold text-emerald-700 dark:text-emerald-400">
            <Lock className="h-3 w-3" aria-hidden="true" />
            端末内完結
          </span>
        </div>
      </div>
    </header>
  );
}
