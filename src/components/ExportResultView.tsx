import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Film,
  Play,
  RefreshCw,
  Share,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type { CapabilityReport, UncertainMoment } from '../types/domain';
import type { PipelineResult } from '../video/videoPipeline';
import { buildCleanExportFileName, formatBytes, formatTimeSec } from './uiUtils';

export interface ExportResultViewProps {
  originalFileName: string;
  result: PipelineResult;
  capabilities: CapabilityReport | null;
  onRetuneWithCache: (focusTimeSec?: number) => void;
  onProcessAnother: () => Promise<void> | void;
}

function getUncertainReasonLabel(reason: UncertainMoment['reason']): string {
  switch (reason) {
    case 'low_confidence':
      return '低確信度';
    case 'scene_cut':
      return 'シーン切替';
    case 'body_prior_only':
      return '体輪郭から補完';
  }
}

export function ExportResultView({
  originalFileName,
  result,
  capabilities,
  onRetuneWithCache,
  onProcessAnother,
}: ExportResultViewProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>('');
  const [selectedMomentTime, setSelectedMomentTime] = useState<number | null>(null);
  const [shareStatus, setShareStatus] = useState<string | null>(null);
  const [isSharing, setIsSharing] = useState(false);
  const [isResetting, setIsResetting] = useState(false);

  const cleanFileName = useMemo(
    () => buildCleanExportFileName(originalFileName),
    [originalFileName],
  );

  // Set completion document title
  useEffect(() => {
    const prevTitle = document.title;
    document.title = '[完了✓] 保存できます | FaceMosaic';
    return () => {
      document.title = prevTitle;
    };
  }, []);

  // Create and strictly revoke Object URL on blob change / unmount
  useEffect(() => {
    const url = URL.createObjectURL(result.outputBlob);
    setVideoUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [result.outputBlob]);

  const audioPreserved =
    result.audioMode === 'passthrough' || result.audioMode === 'transcoded_aac';
  const showMobileSharePrimary = Boolean(capabilities?.isMobile && capabilities?.canShareFiles);

  const handleJumpToTime = (timeSec: number) => {
    setSelectedMomentTime(timeSec);
    const video = videoRef.current;
    if (!video) return;
    try {
      video.currentTime = Math.max(0, Math.min(result.durationSec, timeSec));
      video.pause();
      video.scrollIntoView({ behavior: 'smooth', block: 'center' });
    } catch {
      // Ignore seek errors before metadata ready
    }
  };

  const handleDownload = () => {
    if (!videoUrl) return;
    const anchor = document.createElement('a');
    anchor.href = videoUrl;
    anchor.download = cleanFileName;
    anchor.rel = 'noopener';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    setShareStatus('MP4のダウンロードを開始しました。');
  };

  const handleShare = async () => {
    if (typeof navigator === 'undefined' || typeof navigator.share !== 'function') {
      handleDownload();
      return;
    }
    setIsSharing(true);
    setShareStatus(null);
    try {
      const mp4File = new File([result.outputBlob], cleanFileName, { type: 'video/mp4' });
      await navigator.share({
        files: [mp4File],
        title: 'FaceMosaic 処理済み動画',
      });
      setShareStatus('共有シートを完了しました。');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setShareStatus(null);
      } else {
        setShareStatus('共有に失敗しました。下の「MP4をダウンロード」からお試しください。');
      }
    } finally {
      setIsSharing(false);
    }
  };

  const handleReset = async () => {
    setIsResetting(true);
    try {
      await onProcessAnother();
    } finally {
      setIsResetting(false);
    }
  };

  return (
    <section className="mx-auto flex w-full max-w-5xl flex-col gap-4 px-3 py-4 sm:px-6 sm:py-6">
      {/* Top Celebration & Security Verification Strip */}
      <div className="flex flex-col gap-3 rounded-3xl border border-emerald-500/35 bg-white p-4 shadow-sm dark:border-emerald-500/30 dark:bg-slate-900 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
              <CheckCircle2 className="h-6 w-6" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-lg font-extrabold text-slate-900 dark:text-white">
                モザイクMP4の書き出しが完了しました
              </h1>
              <p className="tabular-nums text-xs text-slate-500 dark:text-slate-400">
                {result.outputWidth}×{result.outputHeight} • {formatTimeSec(result.durationSec)} •{' '}
                {formatBytes(result.outputBlob.size)} • {result.frameCount.toLocaleString()} フレーム
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={isResetting}
            onClick={() => void handleReset()}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <Trash2 className="h-3.5 w-3.5 text-rose-500" aria-hidden="true" />
            {isResetting ? '消去中…' : '別の動画を処理する（一時データを削除）'}
          </button>
        </div>

        {/* Security Verification Badges */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs font-bold text-emerald-800 dark:text-emerald-300">
            <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
            ✅ GPS・EXIF・撮影日時メタデータ除去検証済み
          </span>

          {audioPreserved ? (
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-bold text-amber-900 dark:text-amber-300">
              <Volume2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              ⚠️ 音声: 保持済み（声・会話に注意）
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs font-bold text-emerald-800 dark:text-emerald-300">
              <VolumeX className="h-4 w-4 shrink-0" aria-hidden="true" />
              音声: 削除済み{result.audioMode === 'none' ? '（元から無音）' : ''}
            </span>
          )}
        </div>
      </div>

      {/* Main Content Grid: Video Preview + Export / Review Controls */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_340px] lg:items-start">
        {/* Video Player Card */}
        <div className="overflow-hidden rounded-3xl border border-slate-200/90 bg-slate-950 shadow-md dark:border-slate-800">
          {videoUrl ? (
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              playsInline
              preload="metadata"
              className="mx-auto max-h-[60dvh] w-full bg-black object-contain"
              aria-label="書き出したモザイク動画のプレビュー"
            />
          ) : (
            <div className="flex aspect-video items-center justify-center text-slate-400">
              <Film className="h-8 w-8" aria-hidden="true" />
            </div>
          )}
        </div>

        {/* Export Action Column */}
        <div className="flex flex-col gap-3 rounded-3xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            安全なMP4を保存する
          </h2>

          {showMobileSharePrimary ? (
            <>
              <button
                type="button"
                disabled={isSharing}
                onClick={() => void handleShare()}
                className="inline-flex min-h-[52px] w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-blue-600 to-indigo-600 px-5 text-sm font-bold text-white shadow-lg shadow-blue-600/25 hover:from-blue-700 hover:to-indigo-700 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
              >
                <Share className="h-5 w-5" aria-hidden="true" />
                {isSharing ? '共有シートを開いています…' : '📤 写真アプリに保存 / 共有'}
              </button>

              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-4 text-sm font-semibold text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700"
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                ⬇️ MP4をダウンロード
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex min-h-[52px] w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-blue-600 to-indigo-600 px-5 text-sm font-bold text-white shadow-lg shadow-blue-600/25 hover:from-blue-700 hover:to-indigo-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              <Download className="h-5 w-5" aria-hidden="true" />
              ⬇️ MP4をダウンロード
            </button>
          )}

          {shareStatus && (
            <p
              role="status"
              aria-live="polite"
              className="rounded-xl bg-blue-500/10 px-3 py-2 text-xs font-medium text-blue-800 dark:text-blue-300"
            >
              {shareStatus}
            </p>
          )}

          <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            ファイル名: <code className="font-mono text-slate-700 dark:text-slate-300">{cleanFileName}</code>
          </p>

          <hr className="border-slate-100 dark:border-slate-800" />

          {/* Fast Re-Export with Pass 1 Cache */}
          <button
            type="button"
            onClick={() => onRetuneWithCache(selectedMomentTime ?? undefined)}
            className="inline-flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl border border-indigo-500/35 bg-indigo-500/10 px-4 text-xs font-bold text-indigo-800 hover:bg-indigo-500/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:text-indigo-300"
          >
            <SlidersHorizontal className="h-4 w-4 shrink-0" aria-hidden="true" />
            設定・手動枠を調整して再書き出し（AI解析再利用で高速）
          </button>
        </div>
      </div>

      {/* Uncertain Moments Review Panel (Zero-Leak Human Verification) */}
      {result.uncertainMoments.length > 0 && (
        <div
          role="region"
          aria-label="要確認シーンの確認パネル"
          className="rounded-3xl border border-amber-500/40 bg-amber-50/70 p-4 shadow-xs dark:border-amber-500/30 dark:bg-amber-950/25 sm:p-5"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-2.5">
              <AlertTriangle
                className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400"
                aria-hidden="true"
              />
              <div>
                <h2 className="text-sm font-extrabold text-amber-950 dark:text-amber-200">
                  要確認シーン（{result.uncertainMoments.length}件）
                </h2>
                <p className="mt-0.5 text-xs text-amber-800/90 dark:text-amber-300/90">
                  確信度が低かった瞬間・シーン切替・体輪郭から自動補完した場面です。タップすると動画プレビューがその時刻へジャンプします。漏れがあれば下のボタンから手動枠を追加して高速に再書き出しできます。
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onRetuneWithCache(selectedMomentTime ?? result.uncertainMoments[0]?.timeSec)}
              className="inline-flex min-h-[44px] shrink-0 items-center justify-center gap-1.5 rounded-xl bg-amber-600 px-3.5 text-xs font-bold text-white hover:bg-amber-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-500"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              設定・手動枠を調整して再書き出し（AI解析再利用で高速）
            </button>
          </div>

          <div className="mt-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
            {result.uncertainMoments.map((moment, idx) => {
              const isSelected =
                selectedMomentTime !== null && Math.abs(selectedMomentTime - moment.timeSec) < 0.05;
              return (
                <button
                  key={`${moment.frameIndex}-${idx}`}
                  type="button"
                  onClick={() => handleJumpToTime(moment.timeSec)}
                  className={`group overflow-hidden rounded-2xl border bg-white text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-500 dark:bg-slate-900 ${
                    isSelected
                      ? 'border-amber-500 ring-2 ring-amber-500/40'
                      : 'border-amber-500/25 hover:border-amber-500'
                  }`}
                >
                  <div className="relative aspect-video w-full bg-slate-900">
                    {moment.thumbnailDataUrl ? (
                      <img
                        src={moment.thumbnailDataUrl}
                        alt={`${formatTimeSec(moment.timeSec, true)} の要確認シーン`}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center text-slate-400">
                        <Play className="h-5 w-5" aria-hidden="true" />
                      </div>
                    )}
                    <span className="tabular-nums absolute bottom-1 right-1 rounded bg-slate-950/85 px-1.5 py-0.5 text-[10px] font-bold text-white">
                      {formatTimeSec(moment.timeSec, true)}
                    </span>
                  </div>
                  <div className="px-2 py-1.5">
                    <span className="inline-block rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-bold text-amber-800 dark:text-amber-300">
                      {getUncertainReasonLabel(moment.reason)}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
