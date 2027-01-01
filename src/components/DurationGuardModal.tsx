import { useEffect } from 'react';
import { Clock, Film, Scissors } from 'lucide-react';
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
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
    >
      <div className="w-full max-w-md rounded-3xl border border-slate-200 bg-white p-6 shadow-2xl dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-600 dark:text-amber-400">
          <Clock className="h-6 w-6" aria-hidden="true" />
        </div>

        <h2
          id="duration-guard-title"
          className="text-lg font-extrabold text-slate-900 dark:text-white"
        >
          動画の長さが上限（5分）を超えています
        </h2>

        <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
          選択された動画「<span className="font-semibold">{fileName}</span>」の長さは{' '}
          <strong className="tabular-nums text-amber-700 dark:text-amber-300">
            {formatTimeSec(durationSec)}
          </strong>{' '}
          です。安全かつ高速に端末内処理を行うため、1回の処理上限は <strong>5:00</strong> までとなっています。
        </p>

        <div className="mt-5 flex flex-col gap-2.5">
          <button
            type="button"
            onClick={onTrimAndContinue}
            className="inline-flex min-h-[50px] w-full items-center justify-center gap-2 rounded-2xl bg-blue-600 px-4 text-sm font-bold text-white shadow-sm hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            <Scissors className="h-4 w-4" aria-hidden="true" />
            最初の5分間（0:00〜5:00）だけ処理する
          </button>

          <button
            type="button"
            onClick={onChooseAnother}
            className="inline-flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-4 text-sm font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <Film className="h-4 w-4" aria-hidden="true" />
            別の動画を選ぶ
          </button>
        </div>
      </div>
    </div>
  );
}
