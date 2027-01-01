import { useEffect, useState } from 'react';
import { Dices, Loader2, Minus, Plus, X } from 'lucide-react';
import { MEDIA_LIMITS } from '../config/constants';
import type { FilmstripSample } from '../types/domain';
import { formatTimeSec } from './uiUtils';

export interface FilmstripPickerProps {
  slot: 1 | 2;
  currentTimeSec: number;
  durationSec: number;
  samples: FilmstripSample[];
  isExtracting: boolean;
  onSelectTime: (timeSec: number) => void;
  onAutoReselect: () => void;
  onClose: () => void;
}

export function FilmstripPicker({
  slot,
  currentTimeSec,
  durationSec,
  samples,
  isExtracting,
  onSelectTime,
  onAutoReselect,
  onClose,
}: FilmstripPickerProps) {
  const maxDuration = Math.max(0.5, Math.min(durationSec, MEDIA_LIMITS.MAX_DURATION_SEC));
  const [sliderTime, setSliderTime] = useState<number>(() =>
    Math.min(maxDuration, Math.max(0, currentTimeSec)),
  );

  useEffect(() => {
    setSliderTime(Math.min(maxDuration, Math.max(0, currentTimeSec)));
  }, [currentTimeSec, maxDuration]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const commitTime = (nextTime: number) => {
    const clamped = Number(Math.max(0, Math.min(maxDuration, nextTime)).toFixed(1));
    setSliderTime(clamped);
    onSelectTime(clamped);
  };

  const panelContent = (
    <div className="flex flex-col gap-3">
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center rounded-lg bg-blue-600/15 px-2 py-0.5 text-xs font-bold text-blue-700 dark:text-blue-300">
            シーン{slot}
          </span>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            確認したい場面を変更
          </h3>
          {isExtracting && (
            <span className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              抽出中…
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="シーン選択を閉じる"
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>

      {/* 16 Thumbnails Grid / Horizontal Strip */}
      <div
        role="listbox"
        aria-label={`シーン${slot}の候補フレーム一覧`}
        className="grid grid-cols-4 gap-1.5 sm:grid-cols-8"
      >
        {samples.map((sample, idx) => {
          const isSelected = Math.abs(sample.timeSec - currentTimeSec) < 0.75;
          const hasHeads = sample.headCount > 0;
          return (
            <button
              key={`${sample.timeSec}-${idx}`}
              type="button"
              role="option"
              aria-selected={isSelected}
              disabled={isExtracting}
              onClick={() => commitTime(sample.timeSec)}
              className={`group relative overflow-hidden rounded-xl border text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                isSelected
                  ? 'border-blue-500 ring-2 ring-blue-500/40'
                  : 'border-slate-200 hover:border-blue-400 dark:border-slate-700 dark:hover:border-blue-500'
              }`}
            >
              <div className="aspect-video w-full bg-slate-900">
                {sample.thumbnailUrl ? (
                  <img
                    src={sample.thumbnailUrl}
                    alt={`${formatTimeSec(sample.timeSec)} のフレーム`}
                    className="h-full w-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-[10px] text-slate-400">
                    {formatTimeSec(sample.timeSec)}
                  </div>
                )}
              </div>

              {/* Time & Head Count Overlay */}
              <div className="flex items-center justify-between gap-1 bg-slate-950/85 px-1.5 py-0.5 text-[10px] text-white">
                <span className="tabular-nums font-medium">{formatTimeSec(sample.timeSec)}</span>
                {hasHeads ? (
                  <span className="inline-flex items-center gap-0.5 font-semibold text-emerald-400">
                    <span aria-hidden="true">●</span>
                    <span>{sample.headCount}名検出</span>
                  </span>
                ) : (
                  <span className="text-slate-400">0名</span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Fine 0.5s Time Slider + Quick Step Controls */}
      <div className="rounded-2xl border border-slate-200/80 bg-slate-50/90 p-3 dark:border-slate-800 dark:bg-slate-950/70">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label
            htmlFor={`filmstrip-slider-${slot}`}
            className="font-semibold text-slate-700 dark:text-slate-200"
          >
            細かく位置を調整（0.5秒刻み）
          </label>
          <span className="tabular-nums font-bold text-blue-600 dark:text-blue-400">
            {formatTimeSec(sliderTime, true)} / {formatTimeSec(maxDuration)}
          </span>
        </div>

        <input
          id={`filmstrip-slider-${slot}`}
          type="range"
          min={0}
          max={maxDuration}
          step={0.5}
          value={sliderTime}
          disabled={isExtracting}
          aria-valuetext={`${formatTimeSec(sliderTime, true)}`}
          onChange={(e) => setSliderTime(Number(e.target.value))}
          onPointerUp={(e) => commitTime(Number(e.currentTarget.value))}
          onKeyUp={(e) => {
            if (
              e.key === 'ArrowLeft' ||
              e.key === 'ArrowRight' ||
              e.key === 'Home' ||
              e.key === 'End'
            ) {
              commitTime(Number(e.currentTarget.value));
            }
          }}
          className="mosaic-slider w-full"
        />

        <div className="mt-1 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={isExtracting || sliderTime <= 0}
              onClick={() => commitTime(sliderTime - 1)}
              className="inline-flex min-h-[44px] items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Minus className="h-3.5 w-3.5" aria-hidden="true" />
              1秒
            </button>
            <button
              type="button"
              disabled={isExtracting || sliderTime >= maxDuration}
              onClick={() => commitTime(sliderTime + 1)}
              className="inline-flex min-h-[44px] items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              1秒
            </button>
          </div>

          <button
            type="button"
            disabled={isExtracting}
            onClick={onAutoReselect}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-3.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-500/15 disabled:opacity-50 dark:text-indigo-300"
          >
            <Dices className="h-4 w-4" aria-hidden="true" />
            自動で選び直す
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop inline expandable panel */}
      <div className="hidden rounded-2xl border border-blue-500/30 bg-white p-3.5 shadow-md dark:bg-slate-900 lg:block">
        {panelContent}
      </div>

      {/* Mobile clean modal bottom drawer */}
      <div
        className="fixed inset-0 z-50 flex items-end justify-center bg-slate-950/60 backdrop-blur-xs lg:hidden"
        role="dialog"
        aria-modal="true"
        aria-label={`シーン${slot}の場面変更`}
        onClick={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        <div className="max-h-[85dvh] w-full overflow-y-auto rounded-t-3xl border-t border-slate-200 bg-white p-4 pb-[max(1rem,env(safe-area-inset-bottom))] shadow-2xl dark:border-slate-800 dark:bg-slate-900">
          <div className="mx-auto mb-3 h-1.5 w-12 rounded-full bg-slate-300 dark:bg-slate-700" aria-hidden="true" />
          {panelContent}
        </div>
      </div>
    </>
  );
}
