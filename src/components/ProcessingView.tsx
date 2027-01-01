import { useEffect } from 'react';
import { Bell, Check, Loader2, Sun } from 'lucide-react';
import type { CapabilityReport, ProcessingProgress } from '../types/domain';
import { formatEtaSec } from './uiUtils';

export interface ProcessingViewProps {
  fileName: string;
  progress: ProcessingProgress;
  capabilities: CapabilityReport | null;
  wakeLockEnabled: boolean;
  wakeLockActive: boolean;
  notifyOnComplete: boolean;
  notificationPermission: NotificationPermission | 'unsupported';
  onToggleWakeLock: () => void;
  onToggleNotify: () => Promise<void> | void;
  onCancel: () => void;
}

const STAGE_ITEMS: ReadonlyArray<{
  id: 'pass1' | 'track' | 'pass2' | 'verify';
  label: string;
}> = [
  { id: 'pass1', label: '人物の検出と追尾' },
  { id: 'track', label: 'モザイク位置の補正' },
  { id: 'pass2', label: 'モザイク適用とMP4書き出し' },
  { id: 'verify', label: '出力ファイルの確認' },
];

function getStageIndex(stage: ProcessingProgress['stage']): number {
  switch (stage) {
    case 'preparing':
    case 'pass1_analyze':
      return 0;
    case 'bidirectional_track':
      return 1;
    case 'pass2_render':
    case 'muxing':
      return 2;
    case 'verifying':
      return 3;
  }
}

function getStageHeadline(stage: ProcessingProgress['stage']): string {
  switch (stage) {
    case 'preparing':
      return '処理の準備をしています…';
    case 'pass1_analyze':
      return '人物の検出と追尾をしています…';
    case 'bidirectional_track':
      return 'モザイク位置を補正しています…';
    case 'pass2_render':
      return 'モザイクを適用してMP4を作成しています…';
    case 'muxing':
      return '映像と音声を結合しています…';
    case 'verifying':
      return '出力ファイルを確認しています…';
  }
}

export function ProcessingView({
  fileName,
  progress,
  capabilities,
  wakeLockEnabled,
  wakeLockActive,
  notifyOnComplete,
  notificationPermission,
  onToggleWakeLock,
  onToggleNotify,
  onCancel,
}: ProcessingViewProps) {
  const clampedPct = Math.max(0, Math.min(100, Math.round(progress.overallPct)));
  const currentStageIdx = getStageIndex(progress.stage);
  const isMobile = capabilities?.isMobile ?? false;

  useEffect(() => {
    const prevTitle = document.title;
    document.title = `(${clampedPct}%) 処理中 - FaceMosaic`;
    return () => {
      document.title = prevTitle;
    };
  }, [clampedPct]);

  return (
    <section className="mx-auto flex w-full max-w-xl flex-col gap-4 px-4 py-8">
      <div className="rounded-xl border border-neutral-200 bg-white p-6 dark:border-neutral-800 dark:bg-neutral-900">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-xs text-neutral-500 dark:text-neutral-400" title={fileName}>
              {fileName}
            </p>
            <h1
              role="status"
              aria-live="polite"
              className="mt-1 text-base font-bold text-neutral-900 dark:text-neutral-100 sm:text-lg"
            >
              {getStageHeadline(progress.stage)}
            </h1>
          </div>
          <span className="tabular-nums shrink-0 text-2xl font-bold text-neutral-900 dark:text-neutral-100">
            {clampedPct}%
          </span>
        </div>

        {/* Standard Progress Bar */}
        <div
          role="progressbar"
          aria-valuenow={clampedPct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="処理の進捗"
          className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-neutral-200 dark:bg-neutral-800"
        >
          <svg
            className="block h-full w-full"
            viewBox="0 0 100 10"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <rect
              x="0"
              y="0"
              width={Math.max(2, clampedPct)}
              height="10"
              rx="5"
              className="fill-blue-600 transition-all duration-300 dark:fill-blue-500"
            />
          </svg>
        </div>

        {/* Numeric Metrics */}
        <dl className="mt-4 grid grid-cols-3 gap-2 rounded-lg border border-neutral-200 bg-neutral-50 p-3 text-center dark:border-neutral-800 dark:bg-neutral-950">
          <div>
            <dt className="text-[11px] text-neutral-500 dark:text-neutral-400">残り時間の目安</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              {formatEtaSec(progress.etaSec)}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] text-neutral-500 dark:text-neutral-400">処理速度</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              {progress.fps > 0.1 ? `${progress.fps.toFixed(1)} fps` : '—'}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] text-neutral-500 dark:text-neutral-400">フレーム</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              {progress.currentFrame.toLocaleString()} / {Math.max(1, progress.totalFrames).toLocaleString()}
            </dd>
          </div>
        </dl>

        {/* Simple Stage List */}
        <ol className="mt-5 space-y-2 border-t border-neutral-100 pt-4 dark:border-neutral-800">
          {STAGE_ITEMS.map((item, idx) => {
            const isDone = idx < currentStageIdx;
            const isActive = idx === currentStageIdx;
            return (
              <li
                key={item.id}
                className={`flex items-center gap-2.5 text-xs ${
                  isActive
                    ? 'font-semibold text-neutral-900 dark:text-neutral-100'
                    : isDone
                      ? 'text-neutral-600 dark:text-neutral-400'
                      : 'text-neutral-400 dark:text-neutral-500'
                }`}
              >
                {isDone ? (
                  <Check className="h-4 w-4 shrink-0 text-green-600 dark:text-green-400" aria-hidden="true" />
                ) : isActive ? (
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin text-blue-600 dark:text-blue-400" aria-hidden="true" />
                ) : (
                  <span className="inline-block h-4 w-4 shrink-0 text-center text-[11px]" aria-hidden="true">
                    {idx + 1}.
                  </span>
                )}
                <span>{item.label}</span>
              </li>
            );
          })}
        </ol>

        {/* Plain Background / Continuity Guidance */}
        <p className="mt-4 rounded-lg bg-neutral-50 px-3 py-2.5 text-xs leading-relaxed text-neutral-600 dark:bg-neutral-950 dark:text-neutral-400">
          {isMobile
            ? '画面をつけたままお待ちください。別アプリへ切り替えて中断した場合も、端末内に残った一時データから整理できます。'
            : '別のタブで作業していても処理は継続します。このタブは閉じずにお待ちください。'}
        </p>

        {/* Simple Options */}
        <div className="mt-4 flex flex-col gap-2 sm:flex-row">
          {capabilities?.wakeLockSupported && (
            <button
              type="button"
              role="switch"
              aria-checked={wakeLockEnabled}
              onClick={onToggleWakeLock}
              className={`inline-flex min-h-[42px] flex-1 items-center justify-between gap-2 rounded-lg border px-3 text-xs font-medium ${
                wakeLockEnabled
                  ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500 dark:bg-blue-950/40 dark:text-blue-200'
                  : 'border-neutral-300 bg-white text-neutral-700 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
                処理中の画面スリープ防止
              </span>
              <span>{wakeLockEnabled ? (wakeLockActive ? 'ON' : '待機') : 'OFF'}</span>
            </button>
          )}

          {notificationPermission !== 'unsupported' && (
            <button
              type="button"
              role="switch"
              aria-checked={notifyOnComplete}
              disabled={notificationPermission === 'denied'}
              onClick={() => void onToggleNotify()}
              className={`inline-flex min-h-[42px] flex-1 items-center justify-between gap-2 rounded-lg border px-3 text-xs font-medium disabled:opacity-50 ${
                notifyOnComplete
                  ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500 dark:bg-blue-950/40 dark:text-blue-200'
                  : 'border-neutral-300 bg-white text-neutral-700 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <Bell className="h-3.5 w-3.5" aria-hidden="true" />
                完了時に通知する
              </span>
              <span>
                {notificationPermission === 'denied'
                  ? '許可なし'
                  : notifyOnComplete
                    ? 'ON'
                    : 'OFF'}
              </span>
            </button>
          )}
        </div>

        {/* Cancel Button */}
        <div className="mt-5 flex justify-end border-t border-neutral-100 pt-4 dark:border-neutral-800">
          <button
            type="button"
            onClick={onCancel}
            className="min-h-[42px] rounded-lg border border-neutral-300 bg-white px-4 text-xs font-medium text-neutral-700 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
          >
            処理を中止
          </button>
        </div>
      </div>
    </section>
  );
}
