import { useEffect } from 'react';

export interface AudioFallbackModalProps {
  audioCodec?: string;
  onContinueWithoutAudio: () => void;
  onCancel: () => void;
}

export function AudioFallbackModal({
  audioCodec,
  onContinueWithoutAudio,
  onCancel,
}: AudioFallbackModalProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onCancel();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onCancel]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="audio-fallback-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
    >
      <div className="w-full max-w-md rounded-xl border border-neutral-200 bg-white p-6 shadow-lg dark:border-neutral-800 dark:bg-neutral-900">
        <h2
          id="audio-fallback-title"
          className="text-base font-bold text-neutral-900 dark:text-neutral-100"
        >
          元の音声をそのまま変換できません
        </h2>

        <p className="mt-2 text-sm leading-relaxed text-neutral-600 dark:text-neutral-400">
          この動画の音声{audioCodec ? `（${audioCodec}）` : ''}は、お使いのブラウザではMP4向けの形式（AAC）へ変換できません。音声なしで書き出すか、中止してください。
        </p>

        <div className="mt-5 flex flex-col gap-2">
          <button
            type="button"
            onClick={onContinueWithoutAudio}
            className="min-h-[44px] w-full rounded-lg bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
          >
            音声なしで書き出す
          </button>

          <button
            type="button"
            onClick={onCancel}
            className="min-h-[44px] w-full rounded-lg border border-neutral-300 bg-white px-4 text-sm font-medium text-neutral-700 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
          >
            中止する
          </button>
        </div>
      </div>
    </div>
  );
}
