import { useRef, useState } from 'react';
import {
  AlertTriangle,
  Clock,
  ExternalLink,
  Film,
  History,
  Loader2,
  Lock,
  ScanFace,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';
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
      <section className="mx-auto flex max-w-xl flex-col items-center justify-center px-4 py-12 text-center">
        <div className="w-full rounded-3xl border border-amber-500/40 bg-white p-6 shadow-lg dark:bg-slate-900 sm:p-8">
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-600 dark:text-amber-400">
            <ShieldAlert className="h-8 w-8" aria-hidden="true" />
          </div>
          <h1 className="text-lg font-bold text-slate-900 dark:text-white">
            埋め込みフレーム内でのファイル処理はブロックされています
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            セキュリティとプライバシー保護（クリックジャッキング防止・Cross-Origin Isolation）のため、埋め込みページ内では動画ファイルを選択できません。直接タブで開いてご利用ください。
          </p>
          <a
            href={typeof window !== 'undefined' ? window.location.href : './'}
            target="_blank"
            rel="noopener noreferrer"
            className="mt-6 inline-flex min-h-[48px] items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2"
          >
            <ExternalLink className="h-4 w-4" aria-hidden="true" />
            新しいタブで直接開く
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
    <section className="mx-auto flex w-full max-w-4xl flex-col gap-4 px-3 py-5 sm:px-6 sm:py-8">
      {/* Recoverable Checkpoint Banner */}
      {recoverableCheckpoint && !isLoading && (
        <div
          role="region"
          aria-label="前回の未完了ジョブ"
          className="rounded-2xl border border-amber-500/35 bg-amber-50/90 p-3.5 shadow-xs dark:border-amber-500/30 dark:bg-amber-950/30"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-2.5">
              <History
                className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400"
                aria-hidden="true"
              />
              <div className="text-sm">
                <p className="font-semibold text-amber-950 dark:text-amber-200">
                  前回の未完了ジョブがあります
                </p>
                <p className="mt-0.5 text-xs text-amber-800/90 dark:text-amber-300/90">
                  端末内に中断時の一時作業データが残っています（セキュリティのため24時間で自動削除されます）。
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setShowCheckpointDetails((prev) => !prev)}
                className="min-h-[44px] rounded-xl border border-amber-600/30 bg-white/80 px-3 text-xs font-semibold text-amber-900 hover:bg-white dark:border-amber-400/30 dark:bg-slate-900/70 dark:text-amber-200"
              >
                {showCheckpointDetails ? '詳細を閉じる' : '確認'}
              </button>
              <button
                type="button"
                disabled={deletingCheckpoint}
                onClick={() => void handleDeleteCheckpoint()}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl bg-amber-600 px-3.5 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-60"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                {deletingCheckpoint ? '削除中…' : '一時データを削除'}
              </button>
            </div>
          </div>

          {showCheckpointDetails && (
            <dl className="mt-3 grid grid-cols-2 gap-2 rounded-xl border border-amber-500/20 bg-white/75 p-3 text-xs dark:bg-slate-900/70 sm:grid-cols-4">
              <div>
                <dt className="text-slate-500 dark:text-slate-400">ファイル名</dt>
                <dd className="truncate font-semibold text-slate-900 dark:text-slate-100">
                  {recoverableCheckpoint.fileName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">サイズ / 長さ</dt>
                <dd className="tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {formatBytes(recoverableCheckpoint.fileSize)} /{' '}
                  {formatTimeSec(recoverableCheckpoint.durationSec)}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">中断時の進捗</dt>
                <dd className="tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {recoverableCheckpoint.stage === 'pass1' ? 'Pass 1 解析' : 'Pass 2 書き出し'}（
                  {recoverableCheckpoint.completedPass2Segments}/{recoverableCheckpoint.totalSegments} チャンク）
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">更新時刻</dt>
                <dd className="tabular-nums font-semibold text-slate-900 dark:text-slate-100">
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

      {/* Hero Header */}
      <div className="text-center">
        <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-3.5 py-1 text-xs font-semibold text-emerald-700 dark:text-emerald-300">
          <Lock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>動画は端末外へ一切送信されません（100% ブラウザ内処理）</span>
        </div>
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
          動画の顔・頭部をAIが360°自動追尾モザイク
        </h1>
        <p className="mx-auto mt-2 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          正面だけでなく横顔・後頭部・速いスポーツの動きまで自動追尾。代表2シーンでモザイクの強さを確認してから、GPS・EXIFを完全除去した安全なMP4を書き出します。
        </p>
      </div>

      {/* Main Dropzone / Loading Card */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className={`relative overflow-hidden rounded-3xl border-2 border-dashed transition-all ${
          isLoading
            ? 'border-blue-500/50 bg-white p-8 shadow-md dark:bg-slate-900/90 sm:p-10'
            : isDragging
              ? 'scale-[1.01] border-blue-500 bg-blue-50/80 p-8 shadow-xl dark:bg-blue-950/35 sm:p-10'
              : 'border-slate-300 bg-white/95 p-7 shadow-sm hover:border-blue-400 hover:shadow-md dark:border-slate-700 dark:bg-slate-900/80 dark:hover:border-blue-500/70 sm:p-10'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/*,.mp4,.mov,.webm,.mkv,.avi"
          className="sr-only"
          aria-label="モザイク処理する動画ファイルを選択"
          disabled={isLoading}
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = '';
          }}
        />

        {isLoading ? (
          <div className="flex flex-col items-center justify-center py-6 text-center" role="status" aria-live="polite">
            <div className="relative mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-500/10 text-blue-600 dark:text-blue-400">
              <Loader2 className="h-9 w-9 animate-spin" aria-hidden="true" />
            </div>
            <p className="text-base font-bold text-slate-900 dark:text-white">
              {loadingStageText}
            </p>
            {loadingProgressPct !== null && (
              <div className="mt-4 w-full max-w-sm">
                <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
                  <span>代表2シーンを自動選定中</span>
                  <span className="tabular-nums font-bold text-blue-600 dark:text-blue-400">
                    {loadingProgressPct}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                  <svg
                    className="block h-full w-full"
                    viewBox="0 0 100 10"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    <rect
                      x="0"
                      y="0"
                      width={Math.max(4, Math.min(100, loadingProgressPct))}
                      height="10"
                      rx="5"
                      className="fill-blue-600 transition-all duration-200 dark:fill-blue-500"
                    />
                  </svg>
                </div>
              </div>
            )}
            <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
              初回のみAIモデル（SHA-256検証済み）を端末内に読み込みます
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center text-center">
            <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-600/15 to-indigo-600/15 text-blue-600 ring-1 ring-blue-500/20 dark:text-blue-400">
              {isDragging ? (
                <Film className="h-8 w-8" aria-hidden="true" />
              ) : (
                <Upload className="h-8 w-8" aria-hidden="true" />
              )}
            </div>

            <p className="text-base font-bold text-slate-900 dark:text-white sm:text-lg">
              {isDragging
                ? 'ここにドロップして読み込みます'
                : '動画ファイルをドラッグ＆ドロップ、または選択'}
            </p>
            <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400 sm:text-sm">
              対応形式: MP4 / MOV (iPhone) / WebM / MKV / AVI • 最大 5分（目安上限 {maxFileMb}）
            </p>

            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="mt-5 inline-flex min-h-[52px] items-center justify-center gap-2 rounded-2xl bg-blue-600 px-7 text-sm font-bold text-white shadow-md shadow-blue-600/25 transition-all hover:bg-blue-700 active:scale-[0.99] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-slate-900 sm:text-base"
            >
              <Film className="h-5 w-5" aria-hidden="true" />
              動画ファイルを選ぶ
            </button>

            <div className="mt-5 flex flex-wrap items-center justify-center gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1 dark:bg-slate-800/80">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                サーバー送信ゼロ
              </span>
              <span className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1 dark:bg-slate-800/80">
                <AlertTriangle className="h-3.5 w-3.5 text-blue-500" aria-hidden="true" />
                5分超えは先頭5分カットに対応
              </span>
            </div>
          </div>
        )}
      </div>

      {/* 4 Key Trust & Capability Pillars */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 sm:gap-3">
        <div className="rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
            <Lock className="h-4 w-4 shrink-0 text-emerald-500" aria-hidden="true" />
            完全オフライン処理
          </div>
          <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            動画は端末外に一切出ません。出力MP4のGPS・EXIFも自動検証して完全除去します。
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
            <ScanFace className="h-4 w-4 shrink-0 text-blue-500" aria-hidden="true" />
            360°頭部・スポーツ追尾
          </div>
          <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            正面・横顔・後頭部・速い動きを双方向トラッキングで途切れにくく保護します。
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
            <Zap className="h-4 w-4 shrink-0 text-amber-500" aria-hidden="true" />
            GPU高速＆高画質
          </div>
          <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            WebGPU・WebGL2・WebCodecsを活用し、不可逆モザイクを高速に焼き込みます。
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
            <Clock className="h-4 w-4 shrink-0 text-indigo-500" aria-hidden="true" />
            最大5分・スマホ対応
          </div>
          <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
            iPhone・Android・PCのブラウザで動作。完了後は写真アプリ共有やMP4保存が可能。
          </p>
        </div>
      </div>
    </section>
  );
}
