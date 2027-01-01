import { useEffect } from 'react';
import {
  Bell,
  BellOff,
  CheckCircle2,
  Cpu,
  HardDrive,
  Loader2,
  Monitor,
  ShieldCheck,
  Smartphone,
  Sun,
  XCircle,
  Zap,
} from 'lucide-react';
import type { CapabilityReport, ProcessingProgress } from '../types/domain';
import { formatEtaSec } from './uiUtils';

export interface ProcessingViewProps {
  fileName: string;
  progress: ProcessingProgress;
  capabilities: CapabilityReport | null;
  wakeLockEnabled: boolean;
  wakeLockActive: boolean;
  notifyOnComplete: boolean;
  notificationPermission: NotificationPermission | 'unsupported';
  onToggleWakeLock: () => void;
  onToggleNotify: () => Promise<void> | void;
  onCancel: () => void;
}

const STAGE_ITEMS: ReadonlyArray<{
  id: 'pass1' | 'track' | 'pass2' | 'verify';
  label: string;
}> = [
  { id: 'pass1', label: 'Pass 1: 頭部認識・高速追尾中' },
  { id: 'track', label: '双方向アンチリーク補正' },
  { id: 'pass2', label: 'Pass 2: GPU不可逆モザイク描画・MP4エンコード' },
  { id: 'verify', label: 'メタデータ除去検証' },
];

function getStageIndex(stage: ProcessingProgress['stage']): number {
  switch (stage) {
    case 'preparing':
    case 'pass1_analyze':
      return 0;
    case 'bidirectional_track':
      return 1;
    case 'pass2_render':
    case 'muxing':
      return 2;
    case 'verifying':
      return 3;
  }
}

function getStageHeadline(stage: ProcessingProgress['stage']): string {
  switch (stage) {
    case 'preparing':
      return '処理エンジン・エンコーダを準備中…';
    case 'pass1_analyze':
      return 'Pass 1: 頭部認識・高速追尾中';
    case 'bidirectional_track':
      return '双方向アンチリーク補正';
    case 'pass2_render':
      return 'Pass 2: GPU不可逆モザイク描画・MP4エンコード';
    case 'muxing':
      return 'クリーンなMP4コンテナを結合中';
    case 'verifying':
      return 'メタデータ除去検証';
  }
}

export function ProcessingView({
  fileName,
  progress,
  capabilities,
  wakeLockEnabled,
  wakeLockActive,
  notifyOnComplete,
  notificationPermission,
  onToggleWakeLock,
  onToggleNotify,
  onCancel,
}: ProcessingViewProps) {
  const clampedPct = Math.max(0, Math.min(100, Math.round(progress.overallPct)));
  const currentStageIdx = getStageIndex(progress.stage);
  const isMobile = capabilities?.isMobile ?? false;

  // Dynamic document.title during processing
  useEffect(() => {
    const prevTitle = document.title;
    document.title = `[${clampedPct}%] 処理中... | FaceMosaic`;
    return () => {
      document.title = prevTitle;
    };
  }, [clampedPct]);

  // SVG Ring geometry
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (clampedPct / 100) * circumference;

  const isGpuInference = progress.inferenceTier === 'webgpu';
  const isHwVideo = progress.videoTier === 'webcodecs-hw';

  return (
    <section className="mx-auto flex w-full max-w-2xl flex-col gap-4 px-3 py-5 sm:px-6 sm:py-8">
      <div className="rounded-3xl border border-slate-200/90 bg-white p-5 shadow-md dark:border-slate-800 dark:bg-slate-900 sm:p-7">
        {/* Top Row: Ring + Headline */}
        <div className="flex flex-col items-center gap-5 sm:flex-row">
          {/* Progress Ring */}
          <div className="relative flex h-32 w-32 shrink-0 items-center justify-center">
            <svg className="h-32 w-32 -rotate-90" viewBox="0 0 132 132" aria-hidden="true">
              <circle
                cx="66"
                cy="66"
                r={radius}
                strokeWidth="10"
                fill="none"
                className="stroke-slate-200 dark:stroke-slate-800"
              />
              <circle
                cx="66"
                cy="66"
                r={radius}
                strokeWidth="10"
                strokeLinecap="round"
                fill="none"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                className="stroke-blue-600 transition-[stroke-dashoffset] duration-300 dark:stroke-blue-500"
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className="tabular-nums text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                {clampedPct}%
              </span>
              <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                全体進捗
              </span>
            </div>
          </div>

          {/* Current Stage & Metrics */}
          <div className="flex min-w-0 flex-1 flex-col text-center sm:text-left">
            <p className="truncate text-xs font-medium text-slate-500 dark:text-slate-400" title={fileName}>
              対象: {fileName}
            </p>
            <h1
              role="status"
              aria-live="polite"
              className="mt-1 text-lg font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-xl"
            >
              {getStageHeadline(progress.stage)}
            </h1>
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
              {progress.statusNote}
            </p>

            {/* Linear Bar (strict CSP safe SVG) */}
            <div
              role="progressbar"
              aria-valuenow={clampedPct}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label="モザイク処理の全体進捗"
              className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800"
            >
              <svg
                className="block h-full w-full"
                viewBox="0 0 100 10"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <rect
                  x="0"
                  y="0"
                  width={Math.max(2, clampedPct)}
                  height="10"
                  rx="5"
                  className="fill-blue-600 transition-all duration-300 dark:fill-blue-500"
                />
              </svg>
            </div>

            {/* Badges Row: Tier + Segment Checkpoint */}
            <div className="mt-3 flex flex-wrap items-center justify-center gap-2 sm:justify-start">
              <span className="inline-flex items-center gap-1 rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-blue-700 dark:text-blue-300">
                {isGpuInference || isHwVideo ? (
                  <Zap className="h-3 w-3" aria-hidden="true" />
                ) : (
                  <Cpu className="h-3 w-3" aria-hidden="true" />
                )}
                {isGpuInference ? 'WebGPU推論' : progress.inferenceTier === 'wasm-mt' ? 'WASMマルチ' : 'WASM互換'}
                {' • '}
                {isHwVideo ? 'HWエンコード' : 'SW/互換エンコード'}
              </span>

              <span className="tabular-nums inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                <HardDrive className="h-3 w-3" aria-hidden="true" />
                チャンク {progress.completedSegments}/{progress.totalSegments} 保存済
              </span>
            </div>
          </div>
        </div>

        {/* Live Numeric Metrics Grid */}
        <dl className="mt-5 grid grid-cols-3 gap-2 rounded-2xl border border-slate-100 bg-slate-50/80 p-3 text-center dark:border-slate-800 dark:bg-slate-950/60">
          <div>
            <dt className="text-[11px] text-slate-500 dark:text-slate-400">処理速度</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-bold text-slate-900 dark:text-white">
              {progress.fps > 0.1 ? `${progress.fps.toFixed(1)} fps` : '—'}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] text-slate-500 dark:text-slate-400">残り時間目安</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-bold text-slate-900 dark:text-white">
              {formatEtaSec(progress.etaSec)}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] text-slate-500 dark:text-slate-400">フレーム</dt>
            <dd className="tabular-nums mt-0.5 text-sm font-bold text-slate-900 dark:text-white">
              {progress.currentFrame.toLocaleString()} / {Math.max(1, progress.totalFrames).toLocaleString()}
            </dd>
          </div>
        </dl>

        {/* 4-Stage Pipeline Checklist */}
        <ol className="mt-5 space-y-2">
          {STAGE_ITEMS.map((item, idx) => {
            const isDone = idx < currentStageIdx;
            const isActive = idx === currentStageIdx;
            return (
              <li
                key={item.id}
                className={`flex items-center gap-2.5 rounded-xl border px-3 py-2 text-xs transition-colors ${
                  isActive
                    ? 'border-blue-500/40 bg-blue-500/10 font-bold text-blue-900 dark:text-blue-200'
                    : isDone
                      ? 'border-emerald-500/25 bg-emerald-500/5 font-semibold text-emerald-800 dark:text-emerald-300'
                      : 'border-slate-200/70 bg-transparent text-slate-400 dark:border-slate-800 dark:text-slate-500'
                }`}
              >
                {isDone ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" aria-hidden="true" />
                ) : isActive ? (
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin text-blue-500" aria-hidden="true" />
                ) : (
                  <span
                    className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-slate-300 text-[10px] dark:border-slate-700"
                    aria-hidden="true"
                  >
                    {idx + 1}
                  </span>
                )}
                <span>{item.label}</span>
              </li>
            );
          })}
        </ol>

        {/* Honest Platform-Adaptive Background Status Banner */}
        <div
          className={`mt-5 flex items-start gap-2.5 rounded-2xl border p-3.5 text-xs leading-relaxed ${
            isMobile
              ? 'border-sky-500/30 bg-sky-500/10 text-sky-950 dark:text-sky-200'
              : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-950 dark:text-emerald-200'
          }`}
        >
          {isMobile ? (
            <Smartphone className="mt-0.5 h-4 w-4 shrink-0 text-sky-600 dark:text-sky-400" aria-hidden="true" />
          ) : (
            <Monitor className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
          )}
          <p className="font-medium">
            {isMobile
              ? '📱 スリープ防止ON：画面をつけたままにすると最速です。別アプリへ切り替えて中断しても再開しやすい安全設計です'
              : '🟢 バックグラウンド処理対応：別タブで作業しながら待てます（このタブは閉じないでください）'}
          </p>
        </div>

        {/* Wake Lock & Opt-In Notification Toggles */}
        <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2">
          <button
            type="button"
            disabled={!capabilities?.wakeLockSupported}
            onClick={onToggleWakeLock}
            aria-pressed={wakeLockEnabled}
            className={`flex min-h-[48px] items-center justify-between gap-2 rounded-xl border px-3.5 text-left text-xs font-semibold transition-colors disabled:opacity-50 ${
              wakeLockEnabled && wakeLockActive
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-900 dark:text-amber-200'
                : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-200'
            }`}
          >
            <span className="flex items-center gap-2">
              <Sun className="h-4 w-4 shrink-0 text-amber-500" aria-hidden="true" />
              <span>画面スリープ防止 (Wake Lock)</span>
            </span>
            <span className="rounded-md bg-white/80 px-2 py-0.5 text-[11px] font-bold dark:bg-slate-800">
              {!capabilities?.wakeLockSupported
                ? '非対応'
                : wakeLockEnabled
                  ? wakeLockActive
                    ? 'ON'
                    : '待機'
                  : 'OFF'}
            </span>
          </button>

          <button
            type="button"
            disabled={notificationPermission === 'unsupported' || notificationPermission === 'denied'}
            onClick={() => void onToggleNotify()}
            aria-pressed={notifyOnComplete}
            className={`flex min-h-[48px] items-center justify-between gap-2 rounded-xl border px-3.5 text-left text-xs font-semibold transition-colors disabled:opacity-50 ${
              notifyOnComplete
                ? 'border-blue-500/40 bg-blue-500/10 text-blue-900 dark:text-blue-200'
                : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-200'
            }`}
          >
            <span className="flex items-center gap-2">
              {notifyOnComplete ? (
                <Bell className="h-4 w-4 shrink-0 text-blue-500" aria-hidden="true" />
              ) : (
                <BellOff className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
              )}
              <span>🔔 完了したら通知する</span>
            </span>
            <span className="rounded-md bg-white/80 px-2 py-0.5 text-[11px] font-bold dark:bg-slate-800">
              {notificationPermission === 'unsupported'
                ? '非対応'
                : notificationPermission === 'denied'
                  ? '拒否済'
                  : notifyOnComplete
                    ? 'ON'
                    : 'OFF'}
            </span>
          </button>
        </div>

        {/* Footer Security Note + Cancel Button */}
        <div className="mt-5 flex flex-col items-center justify-between gap-3 border-t border-slate-100 pt-4 dark:border-slate-800 sm:flex-row">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
            <ShieldCheck className="h-4 w-4 text-emerald-500" aria-hidden="true" />
            処理中も外部通信は一切発生しません
          </span>
          <button
            type="button"
            onClick={onCancel}
            className="inline-flex min-h-[48px] w-full items-center justify-center gap-1.5 rounded-xl border border-rose-500/35 bg-rose-500/10 px-5 text-xs font-bold text-rose-700 hover:bg-rose-500/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 dark:text-rose-300 sm:w-auto"
          >
            <XCircle className="h-4 w-4" aria-hidden="true" />
            処理を中止する
          </button>
        </div>
      </div>
    </section>
  );
}
