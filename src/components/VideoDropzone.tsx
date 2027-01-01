import { useRef, useState } from 'react';
import { ExternalLink, Film, Loader2, Trash2, Upload } from 'lucide-react';
import type { CapabilityReport, JobCheckpoint } from '../types/domain';
import { formatBytes, formatTimeSec } from './uiUtils';

export interface VideoDropzoneProps {
  onSelectFile: (file: File) => void;
  capabilities: CapabilityReport | null;
  recoverableCheckpoint: JobCheckpoint | null;
  onDismissCheckpoint: () => Promise<void> | void;
  isLoading: boolean;
  loadingStageText: string;
  loadingProgressPct: number | null;
  isFramed: boolean;
}

export function VideoDropzone({
  onSelectFile,
  capabilities,
  recoverableCheckpoint,
  onDismissCheckpoint,
  isLoading,
  loadingStageText,
  loadingProgressPct,
  isFramed,
}: VideoDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showCheckpointDetails, setShowCheckpointDetails] = useState(false);
  const [deletingCheckpoint, setDeletingCheckpoint] = useState(false);

  if (isFramed) {
    return (
      <section className="mx-auto flex max-w-lg flex-col px-4 py-12">
        <div className="rounded-xl border border-neutral-200 bg-white p-6 dark:border-neutral-800 dark:bg-neutral-900">
          <h1 className="text-base font-bold text-neutral-900 dark:text-neutral-100">
            埋め込み画面では利用できません
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-neutral-600 dark:text-neutral-400">
            安全のため、他のページに埋め込まれた状態では動画ファイルを読み込めません。新しいタブで直接開いてください。
          </p>
          <a
            href={typeof window !== 'undefined' ? window.location.href : './'}
            target="_blank"
            rel="noopener noreferrer"
            className="mt-5 inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700"
          >
            <ExternalLink className="h-4 w-4" aria-hidden="true" />
            新しいタブで開く
          </a>
        </div>
      </section>
    );
  }

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0 || isLoading) return;
    const file = files[0];
    if (file) {
      onSelectFile(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isLoading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDeleteCheckpoint = async () => {
    setDeletingCheckpoint(true);
    try {
      await onDismissCheckpoint();
      setShowCheckpointDetails(false);
    } finally {
      setDeletingCheckpoint(false);
    }
  };

  const maxFileMb = capabilities?.isMobile ? '500MB' : '1.5GB';

  return (
    <section className="mx-auto flex w-full max-w-2xl flex-col gap-5 px-4 py-8 sm:py-12">
      {/* Previous Unfinished Job Notice */}
      {recoverableCheckpoint && !isLoading && (
        <div
          role="region"
          aria-label="前回の中断データ"
          className="rounded-xl border border-amber-200 bg-amber-50 p-4 dark:border-amber-900 dark:bg-amber-950/40"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="text-sm">
              <p className="font-semibold text-neutral-900 dark:text-neutral-100">
                前回の途中データが残っています
              </p>
              <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
                不要な場合は削除できます（24時間後に自動削除されます）。
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setShowCheckpointDetails((prev) => !prev)}
                className="min-h-[40px] rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
              >
                {showCheckpointDetails ? '閉じる' : '詳細'}
              </button>
              <button
                type="button"
                disabled={deletingCheckpoint}
                onClick={() => void handleDeleteCheckpoint()}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-red-400"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                {deletingCheckpoint ? '削除中…' : '削除'}
              </button>
            </div>
          </div>

          {showCheckpointDetails && (
            <dl className="mt-3 grid grid-cols-2 gap-2 border-t border-amber-200 pt-3 text-xs dark:border-amber-900 sm:grid-cols-3">
              <div>
                <dt className="text-neutral-500 dark:text-neutral-400">ファイル名</dt>
                <dd className="truncate font-medium text-neutral-900 dark:text-neutral-100">
                  {recoverableCheckpoint.fileName}
                </dd>
              </div>
              <div>
                <dt className="text-neutral-500 dark:text-neutral-400">サイズ / 長さ</dt>
                <dd className="tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                  {formatBytes(recoverableCheckpoint.fileSize)} /{' '}
                  {formatTimeSec(recoverableCheckpoint.durationSec)}
                </dd>
              </div>
              <div>
                <dt className="text-neutral-500 dark:text-neutral-400">保存時刻</dt>
                <dd className="tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                  {new Date(recoverableCheckpoint.updatedAt).toLocaleString('ja-JP', {
                    month: 'short',
                    day: 'numeric',
                    hour: '2-digit',
                    minute: '2-digit',
                  })}
                </dd>
              </div>
            </dl>
          )}
        </div>
      )}

      {/* Simple Title */}
      <div>
        <h1 className="text-xl font-bold text-neutral-900 dark:text-neutral-100 sm:text-2xl">
          動画にモザイクをかける
        </h1>
        <p className="mt-1.5 text-sm text-neutral-600 dark:text-neutral-400">
          選択した動画はブラウザ内で処理され、サーバーへ送信されることはありません。
        </p>
      </div>

      {/* Clean Upload Box */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className={`rounded-xl border-2 border-dashed bg-white p-8 transition-colors dark:bg-neutral-900 sm:p-10 ${
          isLoading
            ? 'border-neutral-300 dark:border-neutral-700'
            : isDragging
              ? 'border-blue-600 bg-blue-50/50 dark:border-blue-500 dark:bg-blue-950/20'
              : 'border-neutral-300 hover:border-neutral-400 dark:border-neutral-700 dark:hover:border-neutral-600'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/*,.mp4,.mov,.webm,.mkv,.avi"
          className="sr-only"
          aria-label="動画ファイルを選択"
          disabled={isLoading}
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = '';
          }}
        />

        {isLoading ? (
          <div className="flex flex-col items-center py-4 text-center" role="status" aria-live="polite">
            <Loader2 className="h-8 w-8 animate-spin text-blue-600 dark:text-blue-400" aria-hidden="true" />
            <p className="mt-3 text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              {loadingStageText}
            </p>
            {loadingProgressPct !== null && (
              <div className="mt-4 w-full max-w-xs">
                <div className="mb-1 flex items-center justify-between text-xs text-neutral-500 dark:text-neutral-400">
                  <span>確認用の場面を読み込んでいます</span>
                  <span className="tabular-nums font-medium text-neutral-700 dark:text-neutral-200">
                    {loadingProgressPct}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-neutral-200 dark:bg-neutral-800">
                  <svg
                    className="block h-full w-full"
                    viewBox="0 0 100 8"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    <rect
                      x="0"
                      y="0"
                      width={Math.max(4, Math.min(100, loadingProgressPct))}
                      height="8"
                      rx="4"
                      className="fill-blue-600 dark:fill-blue-500"
                    />
                  </svg>
                </div>
              </div>
            )}
            <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
              初回のみ検出データの読み込みに数秒かかります
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center text-center">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-lg bg-neutral-100 text-neutral-600 dark:bg-neutral-800 dark:text-neutral-300">
              {isDragging ? (
                <Film className="h-6 w-6" aria-hidden="true" />
              ) : (
                <Upload className="h-6 w-6" aria-hidden="true" />
              )}
            </div>

            <p className="text-sm font-semibold text-neutral-900 dark:text-neutral-100 sm:text-base">
              {isDragging ? 'ここにドロップして読み込み' : 'ここに動画ファイルをドロップ'}
            </p>
            <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
              MP4 / MOV / WebM / MKV / AVI（長さ5分まで・目安 {maxFileMb} 以内）
            </p>

            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="mt-5 inline-flex min-h-[44px] items-center justify-center rounded-lg bg-blue-600 px-6 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-neutral-900"
            >
              ファイルを選択
            </button>
          </div>
        )}
      </div>

      {/* Plain concise notes */}
      <ul className="space-y-1.5 text-xs text-neutral-600 dark:text-neutral-400">
        <li>・正面の顔だけでなく、横顔や後ろ姿、スポーツなど速い動きも自動で追尾します。</li>
        <li>・書き出し前に動画内の2つの場面を見ながら、モザイクの大きさと粗さを調整できます。</li>
        <li>・5分を超える動画を選んだ場合は、先頭5分間のみ処理することもできます。</li>
        <li>・書き出すMP4ファイルから撮影日時や位置情報（GPS）は自動で削除されます。</li>
      </ul>
    </section>
  );
}
