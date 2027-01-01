import { useEffect, useState } from 'react';
import { Loader2, Minus, Plus, RefreshCw, X } from 'lucide-react';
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
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h3 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
            場面 {slot} の位置を変更
          </h3>
          {isExtracting && (
            <span className="inline-flex items-center gap-1 text-xs text-neutral-500 dark:text-neutral-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              読み込み中…
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="閉じる"
          className="inline-flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg text-neutral-500 hover:bg-neutral-100 dark:text-neutral-400 dark:hover:bg-neutral-800"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {/* 16 Thumbnails */}
      <div
        role="listbox"
        aria-label={`場面${slot}の候補一覧`}
        className="grid grid-cols-4 gap-1.5 sm:grid-cols-8"
      >
        {samples.map((sample, idx) => {
          const isSelected = Math.abs(sample.timeSec - currentTimeSec) < 0.75;
          return (
            <button
              key={`${sample.timeSec}-${idx}`}
              type="button"
              role="option"
              aria-selected={isSelected}
              disabled={isExtracting}
              onClick={() => commitTime(sample.timeSec)}
              className={`overflow-hidden rounded-lg border text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                isSelected
                  ? 'border-blue-600 ring-2 ring-blue-600/30'
                  : 'border-neutral-200 hover:border-neutral-400 dark:border-neutral-700 dark:hover:border-neutral-500'
              }`}
            >
              <div className="aspect-video w-full bg-neutral-900">
                {sample.thumbnailUrl ? (
                  <img
                    src={sample.thumbnailUrl}
                    alt={`${formatTimeSec(sample.timeSec)} の場面`}
                    className="h-full w-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-[10px] text-neutral-400">
                    {formatTimeSec(sample.timeSec)}
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between gap-1 bg-neutral-900 px-1.5 py-0.5 text-[10px] text-neutral-200">
                <span className="tabular-nums">{formatTimeSec(sample.timeSec)}</span>
                {sample.headCount > 0 && (
                  <span className="text-green-400">{sample.headCount}人</span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Fine Time Slider */}
      <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3 dark:border-neutral-800 dark:bg-neutral-950">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label
            htmlFor={`filmstrip-slider-${slot}`}
            className="font-medium text-neutral-700 dark:text-neutral-300"
          >
            再生位置（0.5秒単位）
          </label>
          <span className="tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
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
              className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-45 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
            >
              <Minus className="h-3.5 w-3.5" aria-hidden="true" />
              1秒
            </button>
            <button
              type="button"
              disabled={isExtracting || sliderTime >= maxDuration}
              onClick={() => commitTime(sliderTime + 1)}
              className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-45 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              1秒
            </button>
          </div>

          <button
            type="button"
            disabled={isExtracting}
            onClick={onAutoReselect}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            別の場面を自動選択
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <div className="hidden rounded-xl border border-neutral-200 bg-white p-4 shadow-sm dark:border-neutral-800 dark:bg-neutral-900 lg:block">
        {panelContent}
      </div>

      <div
        className="fixed inset-0 z-50 flex items-end justify-center bg-black/50 lg:hidden"
        role="dialog"
        aria-modal="true"
        aria-label={`場面${slot}の変更`}
        onClick={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        <div className="max-h-[85dvh] w-full overflow-y-auto rounded-t-xl border-t border-neutral-200 bg-white p-4 pb-[max(1rem,env(safe-area-inset-bottom))] shadow-lg dark:border-neutral-800 dark:bg-neutral-900">
          <div className="mx-auto mb-3 h-1 w-10 rounded-full bg-neutral-300 dark:bg-neutral-700" aria-hidden="true" />
          {panelContent}
        </div>
      </div>
    </>
  );
}
