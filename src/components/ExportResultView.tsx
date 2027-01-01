import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Download,
  Film,
  Play,
  Share,
  SlidersHorizontal,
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
      return '検出が不安定';
    case 'scene_cut':
      return '場面の切り替わり';
    case 'body_prior_only':
      return '体の位置から推定';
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

  useEffect(() => {
    const prevTitle = document.title;
    document.title = '完了 - FaceMosaic';
    return () => {
      document.title = prevTitle;
    };
  }, []);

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
    setShareStatus('ダウンロードを開始しました。');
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
        title: 'FaceMosaic 動画',
      });
      setShareStatus('共有を完了しました。');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setShareStatus(null);
      } else {
        setShareStatus('共有できませんでした。「MP4をダウンロード」をお試しください。');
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
    <section className="mx-auto flex w-full max-w-5xl flex-col gap-5 px-4 py-6">
      {/* Header Summary */}
      <div className="flex flex-col gap-3 rounded-xl border border-neutral-200 bg-white p-4 dark:border-neutral-800 dark:bg-neutral-900 sm:flex-row sm:items-center sm:justify-between sm:p-5">
        <div>
          <h1 className="text-lg font-bold text-neutral-900 dark:text-neutral-100">
            書き出しが完了しました
          </h1>
          <p className="tabular-nums mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            {result.outputWidth}×{result.outputHeight} / {formatTimeSec(result.durationSec)} /{' '}
            {formatBytes(result.outputBlob.size)}
          </p>
          <div className="mt-2.5 flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1 rounded-md border border-green-200 bg-green-50 px-2 py-0.5 font-medium text-green-800 dark:border-green-900 dark:bg-green-950/40 dark:text-green-300">
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
              位置情報・撮影日時を削除済み
            </span>
            {audioPreserved ? (
              <span className="inline-flex items-center gap-1 rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-medium text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300">
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                音声あり（声や会話にご注意ください）
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-neutral-100 px-2 py-0.5 font-medium text-neutral-700 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300">
                <VolumeX className="h-3.5 w-3.5" aria-hidden="true" />
                音声なし
              </span>
            )}
          </div>
        </div>

        <button
          type="button"
          disabled={isResetting}
          onClick={() => void handleReset()}
          className="inline-flex min-h-[40px] shrink-0 items-center justify-center rounded-lg border border-neutral-300 bg-white px-3.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-200 dark:hover:bg-neutral-700"
        >
          {isResetting ? 'リセット中…' : '別の動画を処理する'}
        </button>
      </div>

      {/* Main Content: Video Preview + Save Actions */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_320px] lg:items-start">
        <div className="overflow-hidden rounded-xl border border-neutral-200 bg-black dark:border-neutral-800">
          {videoUrl ? (
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              playsInline
              preload="metadata"
              className="mx-auto max-h-[60dvh] w-full bg-black object-contain"
              aria-label="書き出した動画のプレビュー"
            />
          ) : (
            <div className="flex aspect-video items-center justify-center text-neutral-400">
              <Film className="h-8 w-8" aria-hidden="true" />
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3 rounded-xl border border-neutral-200 bg-white p-4 dark:border-neutral-800 dark:bg-neutral-900">
          <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
            ファイルの保存
          </h2>

          {showMobileSharePrimary ? (
            <>
              <button
                type="button"
                disabled={isSharing}
                onClick={() => void handleShare()}
                className="inline-flex min-h-[46px] w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
              >
                <Share className="h-4 w-4" aria-hidden="true" />
                {isSharing ? '共有画面を開いています…' : '写真アプリに保存・共有'}
              </button>

              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg border border-neutral-300 bg-white px-4 text-sm font-medium text-neutral-800 hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                MP4をダウンロード
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex min-h-[46px] w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
            >
              <Download className="h-4 w-4" aria-hidden="true" />
              MP4をダウンロード
            </button>
          )}

          {shareStatus && (
            <p
              role="status"
              aria-live="polite"
              className="rounded-lg bg-neutral-100 px-3 py-2 text-xs text-neutral-700 dark:bg-neutral-800 dark:text-neutral-200"
            >
              {shareStatus}
            </p>
          )}

          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            ファイル名: <span className="font-mono text-neutral-700 dark:text-neutral-300">{cleanFileName}</span>
          </p>

          <hr className="border-neutral-200 dark:border-neutral-800" />

          <button
            type="button"
            onClick={() => onRetuneWithCache(selectedMomentTime ?? undefined)}
            className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg border border-neutral-300 bg-white px-3 text-xs font-medium text-neutral-800 hover:bg-neutral-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-100 dark:hover:bg-neutral-700"
          >
            <SlidersHorizontal className="h-4 w-4 shrink-0" aria-hidden="true" />
            設定や手動枠を調整してやり直す
          </button>
        </div>
      </div>

      {/* Optional Uncertain Moments Review */}
      {result.uncertainMoments.length > 0 && (
        <div className="rounded-xl border border-neutral-200 bg-white p-4 dark:border-neutral-800 dark:bg-neutral-900 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                念のため確認をおすすめする場面（{result.uncertainMoments.length}件）
              </h2>
              <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
                タップすると上のプレイヤーがその位置へ移動します。漏れがある場合は「設定や手動枠を調整してやり直す」から修正できます。
              </p>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-6">
            {result.uncertainMoments.map((moment, idx) => {
              const isSelected = selectedMomentTime === moment.timeSec;
              return (
                <button
                  key={`${moment.frameIndex}-${idx}`}
                  type="button"
                  onClick={() => handleJumpToTime(moment.timeSec)}
                  className={`overflow-hidden rounded-lg border text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                    isSelected
                      ? 'border-blue-600 ring-2 ring-blue-600/30'
                      : 'border-neutral-200 hover:border-neutral-400 dark:border-neutral-700 dark:hover:border-neutral-500'
                  }`}
                >
                  <div className="relative aspect-video w-full bg-neutral-900">
                    {moment.thumbnailDataUrl ? (
                      <img
                        src={moment.thumbnailDataUrl}
                        alt={`${formatTimeSec(moment.timeSec)} の確認サムネイル`}
                        className="h-full w-full object-cover"
                        loading="lazy"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center text-neutral-400">
                        <Play className="h-4 w-4" aria-hidden="true" />
                      </div>
                    )}
                    <span className="tabular-nums absolute bottom-1 right-1 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-white">
                      {formatTimeSec(moment.timeSec, true)}
                    </span>
                  </div>
                  <div className="bg-neutral-50 px-2 py-1 text-[11px] text-neutral-700 dark:bg-neutral-950 dark:text-neutral-300">
                    {getUncertainReasonLabel(moment.reason)}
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
