import { useEffect } from 'react';
import { VolumeX, XCircle } from 'lucide-react';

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
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
    >
      <div className="w-full max-w-md rounded-3xl border border-amber-500/40 bg-white p-6 shadow-2xl dark:border-amber-500/35 dark:bg-slate-900">
        <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-600 dark:text-amber-400">
          <VolumeX className="h-6 w-6" aria-hidden="true" />
        </div>

        <h2
          id="audio-fallback-title"
          className="text-lg font-extrabold text-slate-900 dark:text-white"
        >
          元の音声形式をこのブラウザでMP4へ変換できません
        </h2>

        <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
          この動画の音声{audioCodec ? `（${audioCodec}）` : ''}は、現在お使いのブラウザではMP4互換形式（AAC）へ変換できないため、そのままでは音声を保持できません。
          FaceMosaicでは無断で音声を削除しないため、続行方法を選択してください。
        </p>

        <div className="mt-5 flex flex-col gap-2.5">
          <button
            type="button"
            onClick={onContinueWithoutAudio}
            className="inline-flex min-h-[50px] w-full items-center justify-center gap-2 rounded-2xl bg-emerald-600 px-4 text-sm font-bold text-white shadow-sm hover:bg-emerald-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500"
          >
            <VolumeX className="h-4 w-4" aria-hidden="true" />
            音声なしで続行してMP4を作成
          </button>

          <button
            type="button"
            onClick={onCancel}
            className="inline-flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-4 text-sm font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <XCircle className="h-4 w-4" aria-hidden="true" />
            中止する
          </button>
        </div>
      </div>
    </div>
  );
}
