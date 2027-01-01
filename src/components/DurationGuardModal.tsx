import { useEffect } from 'react';
import { formatTimeSec } from './uiUtils';

export interface DurationGuardModalProps {
  fileName: string;
  durationSec: number;
  onTrimAndContinue: () => void;
  onChooseAnother: () => void;
}

export function DurationGuardModal({
  fileName,
  durationSec,
  onTrimAndContinue,
  onChooseAnother,
}: DurationGuardModalProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onChooseAnother();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onChooseAnother]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="duration-guard-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
    >
      <div className="w-full max-w-md rounded-xl border border-neutral-200 bg-white p-6 shadow-lg dark:border-neutral-800 dark:bg-neutral-900">
        <h2
          id="duration-guard-title"
          className="text-base font-bold text-neutral-900 dark:text-neutral-100"
        >
          動画の長さが5分を超えています
        </h2>

        <p className="mt-2 text-sm leading-relaxed text-neutral-600 dark:text-neutral-400">
          選択された動画「<span className="font-medium text-neutral-900 dark:text-neutral-100">{fileName}</span>」は{' '}
          <strong className="tabular-nums text-neutral-900 dark:text-neutral-100">
            {formatTimeSec(durationSec)}
          </strong>{' '}
          です。1回に処理できる長さは5分までとなっています。
        </p>

        <div className="mt-5 flex flex-col gap-2">
          <button
            type="button"
            onClick={onTrimAndContinue}
            className="min-h-[44px] w-full rounded-lg bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
          >
            先頭の5分間（0:00〜5:00）だけ処理する
          </button>

          <button
            type="button"
            onClick={onChooseAnother}
            className="min-h-[44px] w-full rounded-lg border border-neutral-300 bg-white px-4 text-sm font-medium text-neutral-700 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
          >
            別の動画を選ぶ
          </button>
        </div>
      </div>
    </div>
  );
}
