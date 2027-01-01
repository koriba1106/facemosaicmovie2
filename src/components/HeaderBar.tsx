import { useEffect, useRef, useState } from 'react';
import { Check, Moon, Sun, Trash2, X } from 'lucide-react';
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

const STEP_LABELS: ReadonlyArray<{ num: 1 | 2 | 3 | 4; label: string }> = [
  { num: 1, label: '1. 動画選択' },
  { num: 2, label: '2. 調整' },
  { num: 3, label: '3. 処理' },
  { num: 4, label: '4. 保存' },
];

function formatInferenceTierLabel(tier: ExecutionProviderTier): string {
  switch (tier) {
    case 'webgpu':
      return 'WebGPU (GPU)';
    case 'wasm-mt':
      return 'マルチスレッド (CPU)';
    case 'wasm-st':
      return '標準モード (CPU)';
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
  const [infoPopoverOpen, setInfoPopoverOpen] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  const infoPopoverRef = useRef<HTMLDivElement | null>(null);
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
      if (infoPopoverOpen && infoPopoverRef.current && target && !infoPopoverRef.current.contains(target)) {
        setInfoPopoverOpen(false);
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
        setInfoPopoverOpen(false);
        setConfirmClearOpen(false);
      }
    };
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [infoPopoverOpen, confirmClearOpen]);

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
    <header className="sticky top-0 z-30 border-b border-neutral-200 bg-white dark:border-neutral-800 dark:bg-neutral-900">
      <div className="mx-auto flex max-w-[1360px] items-center justify-between gap-2 px-3 py-2 sm:px-5">
        {/* Left: Plain Brand */}
        <div className="flex min-w-0 items-center gap-3">
          <span className="text-base font-bold tracking-tight text-neutral-900 dark:text-neutral-100">
            FaceMosaic
          </span>
          <span className="hidden text-xs text-neutral-500 dark:text-neutral-400 md:inline">
            ブラウザ内処理・外部送信なし
          </span>
        </div>

        {/* Center: Plain Step Indicator */}
        <nav aria-label="手順" className="hidden lg:block">
          <ol className="flex items-center gap-4 text-xs">
            {STEP_LABELS.map((item) => {
              const isCurrent = item.num === activeStepNum;
              const isDone = item.num < activeStepNum;
              return (
                <li key={item.num} className="flex items-center gap-1">
                  <span
                    aria-current={isCurrent ? 'step' : undefined}
                    className={`inline-flex items-center gap-1 pb-0.5 ${
                      isCurrent
                        ? 'border-b-2 border-blue-600 font-semibold text-blue-700 dark:border-blue-400 dark:text-blue-400'
                        : isDone
                          ? 'font-medium text-neutral-700 dark:text-neutral-300'
                          : 'text-neutral-400 dark:text-neutral-500'
                    }`}
                  >
                    {isDone && <Check className="h-3.5 w-3.5 text-green-600 dark:text-green-400" aria-hidden="true" />}
                    <span>{item.label}</span>
                  </span>
                </li>
              );
            })}
          </ol>
        </nav>

        {/* Right: Utility Controls */}
        <div className="flex items-center gap-1.5">
          {/* Device Status Popover */}
          <div className="relative" ref={infoPopoverRef}>
            <button
              type="button"
              onClick={() => {
                setInfoPopoverOpen((prev) => !prev);
                setConfirmClearOpen(false);
              }}
              aria-expanded={infoPopoverOpen}
              aria-haspopup="dialog"
              className="inline-flex min-h-[40px] items-center rounded-lg border border-neutral-300 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
            >
              {isGpuAccelerated ? 'GPU: 有効' : 'CPU処理'}
            </button>

            {infoPopoverOpen && (
              <div
                role="dialog"
                aria-label="動作環境の詳細"
                className="absolute right-0 mt-2 w-72 max-w-[calc(100vw-1.5rem)] rounded-xl border border-neutral-200 bg-white p-4 shadow-lg dark:border-neutral-700 dark:bg-neutral-900"
              >
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                    動作環境
                  </h2>
                  <button
                    type="button"
                    onClick={() => setInfoPopoverOpen(false)}
                    aria-label="閉じる"
                    className="inline-flex h-8 w-8 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                <dl className="space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-neutral-500 dark:text-neutral-400">検出処理</dt>
                    <dd className="font-medium text-neutral-900 dark:text-neutral-100">
                      {formatInferenceTierLabel(effectiveTier)}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-neutral-500 dark:text-neutral-400">WebGPU</dt>
                    <dd className="font-medium text-neutral-900 dark:text-neutral-100">
                      {capabilities?.webGpuSupported ? '利用可能' : '非対応'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-neutral-500 dark:text-neutral-400">WebCodecs</dt>
                    <dd className="font-medium text-neutral-900 dark:text-neutral-100">
                      {capabilities?.webCodecsVideoSupported ? '利用可能' : '互換モード'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-neutral-500 dark:text-neutral-400">画面描画 (WebGL2)</dt>
                    <dd className="font-medium text-neutral-900 dark:text-neutral-100">
                      {capabilities?.webGl2Supported ? '有効' : 'Canvas'}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-neutral-500 dark:text-neutral-400">マルチスレッド</dt>
                    <dd className="font-medium text-neutral-900 dark:text-neutral-100">
                      {capabilities?.crossOriginIsolated ? '有効' : '無効'}
                    </dd>
                  </div>
                </dl>
              </div>
            )}
          </div>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isDark ? 'ライトテーマに切り替え' : 'ダークテーマに切り替え'}
            className="inline-flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg border border-neutral-300 bg-white text-neutral-700 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
          >
            {isDark ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
          </button>

          {/* Clear Temp Data */}
          <div className="relative" ref={clearPopoverRef}>
            <button
              type="button"
              onClick={() => {
                setConfirmClearOpen((prev) => !prev);
                setInfoPopoverOpen(false);
              }}
              aria-expanded={confirmClearOpen}
              aria-haspopup="dialog"
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-neutral-300 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
            >
              <Trash2 className="h-3.5 w-3.5 text-neutral-500 dark:text-neutral-400" aria-hidden="true" />
              <span className="hidden sm:inline">一時データ削除</span>
            </button>

            {confirmClearOpen && (
              <div
                role="dialog"
                aria-label="一時データ削除の確認"
                className="absolute right-0 mt-2 w-72 max-w-[calc(100vw-1.5rem)] rounded-xl border border-neutral-200 bg-white p-4 shadow-lg dark:border-neutral-700 dark:bg-neutral-900"
              >
                <p className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                  一時データを削除しますか？
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-neutral-600 dark:text-neutral-400">
                  {isProcessing
                    ? '実行中の処理を中止し、ブラウザ内に保存された作業データをすべて削除します。'
                    : '読み込んだ動画のプレビューや作業用の一時データをブラウザから削除し、最初の画面に戻ります。'}
                </p>
                <div className="mt-3 flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmClearOpen(false)}
                    className="min-h-[38px] rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
                  >
                    キャンセル
                  </button>
                  <button
                    type="button"
                    disabled={isClearing}
                    onClick={() => void handleConfirmClear()}
                    className="min-h-[38px] rounded-lg bg-red-600 px-3 text-xs font-medium text-white hover:bg-red-700 disabled:opacity-50"
                  >
                    {isClearing ? '削除中…' : '削除する'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Mobile compact step bar */}
      <div className="border-t border-neutral-100 bg-neutral-50 px-3 py-1.5 dark:border-neutral-800 dark:bg-neutral-950 lg:hidden">
        <ol className="mx-auto flex max-w-md items-center justify-between text-[11px]">
          {STEP_LABELS.map((item) => {
            const isCurrent = item.num === activeStepNum;
            const isDone = item.num < activeStepNum;
            return (
              <li
                key={item.num}
                aria-current={isCurrent ? 'step' : undefined}
                className={
                  isCurrent
                    ? 'font-semibold text-blue-700 dark:text-blue-400'
                    : isDone
                      ? 'font-medium text-neutral-700 dark:text-neutral-300'
                      : 'text-neutral-400 dark:text-neutral-500'
                }
              >
                {item.label}
              </li>
            );
          })}
        </ol>
      </div>
    </header>
  );
}
