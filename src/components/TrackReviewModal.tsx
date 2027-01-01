import { useEffect, useMemo, useState } from 'react';
import { Check, X } from 'lucide-react';
import type { TrackSummary } from '../types/domain';

export interface TrackReviewModalProps {
  summaries: TrackSummary[];
  onConfirm: (excludedTrackIds: Set<number>) => void;
  onCancel: () => void;
}

function formatPaddedTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00.0';
  const clamped = Math.max(0, sec);
  const mins = Math.floor(clamped / 60);
  const rem = clamped - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${tenths}`;
}

export function TrackReviewModal({
  summaries,
  onConfirm,
  onCancel,
}: TrackReviewModalProps) {
  const [excludedIds, setExcludedIds] = useState<Set<number>>(() => new Set<number>());

  useEffect(() => {
    setExcludedIds(new Set<number>());
  }, [summaries]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onCancel();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onCancel]);

  const suspiciousIds = useMemo(
    () => summaries.filter((s) => s.suspicious).map((s) => s.trackId),
    [summaries],
  );

  const suspiciousCount = suspiciousIds.length;
  const excludedCount = excludedIds.size;
  const keptCount = Math.max(0, summaries.length - excludedCount);

  const toggleTrack = (trackId: number) => {
    setExcludedIds((prev) => {
      const next = new Set(prev);
      if (next.has(trackId)) {
        next.delete(trackId);
      } else {
        next.add(trackId);
      }
      return next;
    });
  };

  const handleSelectAll = () => {
    setExcludedIds(new Set<number>());
  };

  const handleExcludeSuspicious = () => {
    setExcludedIds(new Set<number>(suspiciousIds));
  };

  const handleExcludeAll = () => {
    setExcludedIds(new Set<number>(summaries.map((s) => s.trackId)));
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="track-review-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-neutral-950/70 p-3 sm:p-5"
    >
      <div className="flex max-h-[90dvh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-neutral-200 bg-white shadow-lg dark:border-neutral-800 dark:bg-neutral-900">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-neutral-200 px-4 py-3.5 dark:border-neutral-800 sm:px-5">
          <div>
            <h2
              id="track-review-title"
              className="text-base font-bold text-neutral-900 dark:text-neutral-100"
            >
              検出対象の確認（誤検出の除外）
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-neutral-600 dark:text-neutral-400">
              人物以外の物体（背景・ポスター・ホールドなど）のチェックを外すと、カメラが動いても動画全体から除外されます。
            </p>
          </div>
          <button
            type="button"
            onClick={onCancel}
            aria-label="閉じる"
            className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg text-neutral-500 hover:bg-neutral-100 hover:text-neutral-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-neutral-400 dark:hover:bg-neutral-800 dark:hover:text-neutral-100"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        {/* Bulk Action Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 bg-neutral-50 px-4 py-2.5 dark:border-neutral-800 dark:bg-neutral-950 sm:px-5">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={handleSelectAll}
              className="min-h-[40px] rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
            >
              すべて選択
            </button>
            <button
              type="button"
              disabled={suspiciousCount === 0}
              onClick={handleExcludeSuspicious}
              className="min-h-[40px] rounded-lg border border-amber-300 bg-amber-50 px-3 text-xs font-medium text-amber-900 hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200 dark:hover:bg-amber-900/60"
            >
              誤検出の疑い ({suspiciousCount}件) を一括除外
            </button>
            <button
              type="button"
              onClick={handleExcludeAll}
              className="min-h-[40px] rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
            >
              すべて除外
            </button>
          </div>

          <div
            role="status"
            aria-live="polite"
            className="tabular-nums text-xs font-semibold text-neutral-700 dark:text-neutral-300"
          >
            適用: {keptCount}件 / 除外: {excludedCount}件
          </div>
        </div>

        {/* Scrollable Track Grid */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-5">
          {summaries.length === 0 ? (
            <div className="rounded-lg border border-neutral-200 bg-neutral-50 py-10 text-center text-sm text-neutral-600 dark:border-neutral-800 dark:bg-neutral-950 dark:text-neutral-400">
              確認対象となる検出トラックはありません。このまま書き出しを開始できます。
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
              {summaries.map((item) => {
                const isIncluded = !excludedIds.has(item.trackId);
                const meanPct = Math.round(item.meanConf * 100);
                const peakPct = Math.round(item.peakConf * 100);
                const flagText =
                  item.flags.length > 0 ? `要確認: ${item.flags.join('・')}` : '要確認';

                return (
                  <button
                    key={item.trackId}
                    type="button"
                    role="checkbox"
                    aria-checked={isIncluded}
                    onClick={() => toggleTrack(item.trackId)}
                    className={`flex flex-col rounded-xl border p-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                      isIncluded
                        ? 'border-blue-600 bg-blue-50/40 dark:border-blue-500 dark:bg-blue-950/30'
                        : 'border-neutral-200 bg-neutral-50 opacity-70 hover:opacity-90 dark:border-neutral-800 dark:bg-neutral-950'
                    }`}
                  >
                    {/* Card Header: Checkbox + Track ID */}
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="flex items-center gap-2 text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        <span
                          aria-hidden="true"
                          className={`inline-flex h-5 w-5 shrink-0 items-center justify-center rounded border ${
                            isIncluded
                              ? 'border-blue-600 bg-blue-600 text-white'
                              : 'border-neutral-400 bg-white dark:border-neutral-600 dark:bg-neutral-900'
                          }`}
                        >
                          {isIncluded && <Check className="h-3.5 w-3.5" />}
                        </span>
                        <span className="tabular-nums">対象 #{item.trackId}</span>
                      </span>
                      <span
                        className={`text-[10px] font-medium ${
                          isIncluded
                            ? 'text-blue-700 dark:text-blue-300'
                            : 'text-neutral-500 dark:text-neutral-400'
                        }`}
                      >
                        {isIncluded ? '適用' : '除外'}
                      </span>
                    </div>

                    {/* Thumbnail */}
                    <div className="mb-2 flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-md bg-neutral-900">
                      {item.thumbnailDataUrl ? (
                        <img
                          src={item.thumbnailDataUrl}
                          alt={`対象 #${item.trackId} のサムネイル`}
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <span className="text-[11px] text-neutral-400">画像なし</span>
                      )}
                    </div>

                    {/* Time Range & Stats */}
                    <div className="tabular-nums text-[11px] font-medium text-neutral-800 dark:text-neutral-200">
                      {formatPaddedTime(item.startSec)} 〜 {formatPaddedTime(item.endSec)}
                    </div>
                    <div className="tabular-nums mt-0.5 text-[10px] text-neutral-600 dark:text-neutral-400">
                      検出 {item.hits}回 / 平均 {meanPct}% / 最大 {peakPct}%
                    </div>

                    {/* Status Badge */}
                    <div className="mt-2">
                      {item.suspicious ? (
                        <span className="inline-block rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-900 dark:border-amber-900 dark:bg-amber-950/70 dark:text-amber-200">
                          {flagText}
                        </span>
                      ) : (
                        <span className="inline-block rounded border border-green-200 bg-green-50 px-1.5 py-0.5 text-[10px] font-medium text-green-800 dark:border-green-900 dark:bg-green-950/60 dark:text-green-200">
                          人物候補
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-col-reverse items-stretch justify-end gap-2 border-t border-neutral-200 bg-neutral-50 px-4 py-3 dark:border-neutral-800 dark:bg-neutral-950 sm:flex-row sm:items-center sm:px-5">
          <button
            type="button"
            onClick={onCancel}
            className="min-h-[44px] rounded-lg border border-neutral-300 bg-white px-4 text-xs font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
          >
            キャンセル
          </button>
          <button
            type="button"
            onClick={() => onConfirm(new Set<number>(excludedIds))}
            className="min-h-[44px] rounded-lg bg-blue-600 px-5 text-xs font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-neutral-950"
          >
            この選択で書き出しを開始
          </button>
        </div>
      </div>
    </div>
  );
}
