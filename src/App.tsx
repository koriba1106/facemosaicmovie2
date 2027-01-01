import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, Check, Copy, X } from 'lucide-react';
import { AudioFallbackModal } from './components/AudioFallbackModal';
import { DualSceneTuner } from './components/DualSceneTuner';
import { DurationGuardModal } from './components/DurationGuardModal';
import { ExportResultView } from './components/ExportResultView';
import { HeaderBar } from './components/HeaderBar';
import { ProcessingView } from './components/ProcessingView';
import { TrackReviewModal } from './components/TrackReviewModal';
import { VideoDropzone } from './components/VideoDropzone';
import {
  buildSafeDiagnostics,
  createDefaultSettings,
  getEffectiveDurationSec,
} from './components/uiUtils';
import { CHECKPOINT_CONFIG } from './config/constants';
import { Deimv2OnnxDetector, type HeadDetectorBackend } from './cv/deimv2Detector';
import { selectRepresentativeTwoScenes } from './cv/sceneSelector';
import { fetchVerifiedAsset } from './security/assetIntegrity';
import {
  validateMediaFilePreflight,
  validateVideoDimensionsAndDuration,
} from './security/preflightValidator';
import {
  clearAllCheckpoints,
  deleteCheckpoint,
  loadLatestRecoverableCheckpoint,
  saveCheckpoint,
} from './storage/checkpointDb';
import {
  checkStorageQuota,
  createSession,
  sweepOrphanSessions,
  wipeAllSessions,
  type OpfsSessionHandle,
} from './storage/opfsSession';
import { WakeLockController } from './storage/wakeLock';
import { acquireExclusiveJobLock, type ExclusiveJobLockHandle } from './storage/webLock';
import type {
  AppStep,
  CapabilityReport,
  ExecutionProviderTier,
  ExtractedScene,
  FilmstripSample,
  JobCheckpoint,
  ManualOverride,
  MosaicSettings,
  ProcessingProgress,
  TrackSummary,
  VideoMetadataSummary,
} from './types/domain';
import { AppError, getUserErrorMessage, type AppErrorCode } from './types/errors';
import { detectCapabilities } from './video/capabilities';
import { disposePreviewRenderer } from './video/mosaicRenderer';
import {
  extractFilmstripSamples,
  extractFrameAtTime,
  probeVideoFile,
  runFullAutoMosaicPipeline,
  type Pass1AnalysisCache,
  type PipelineResult,
} from './video/videoPipeline';

interface ErrorBannerState {
  code: AppErrorCode;
  message: string;
  stage?: string;
  hint?: string;
}

const DEFAULT_PROGRESS: ProcessingProgress = {
  stage: 'preparing',
  overallPct: 0,
  stagePct: 0,
  currentFrame: 0,
  totalFrames: 1,
  completedSegments: 0,
  totalSegments: 1,
  etaSec: null,
  fps: 0,
  inferenceTier: 'wasm-st',
  videoTier: 'video-element-fallback',
  backgroundHidden: false,
  wakeLockActive: false,
  statusNote: '処理の準備をしています…',
};

function detectFramed(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return (
      Boolean((window as unknown as { __FACEMOSAIC_FRAMED__?: boolean }).__FACEMOSAIC_FRAMED__) ||
      window.top !== window.self
    );
  } catch {
    return true;
  }
}

function getInitialNotificationPermission(): NotificationPermission | 'unsupported' {
  if (typeof window === 'undefined' || typeof Notification === 'undefined') {
    return 'unsupported';
  }
  return Notification.permission;
}

export function App() {
  const [step, setStep] = useState<AppStep>('IDLE');
  const [isFramed] = useState<boolean>(() => detectFramed());
  const [isDark, setIsDark] = useState<boolean>(() =>
    typeof document !== 'undefined' ? document.documentElement.classList.contains('dark') : true,
  );
  const [capabilities, setCapabilities] = useState<CapabilityReport | null>(null);
  const [activeInferenceTier, setActiveInferenceTier] = useState<ExecutionProviderTier | null>(null);
  const [recoverableCheckpoint, setRecoverableCheckpoint] = useState<JobCheckpoint | null>(null);

  // Selected video & tuning state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [videoMeta, setVideoMeta] = useState<VideoMetadataSummary | null>(null);
  const [filmstripSamples, setFilmstripSamples] = useState<FilmstripSample[]>([]);
  const [scene1, setScene1] = useState<ExtractedScene | null>(null);
  const [scene2, setScene2] = useState<ExtractedScene | null>(null);
  const [settings, setSettings] = useState<MosaicSettings>(() => createDefaultSettings(false));
  const [manualOverrides, setManualOverrides] = useState<ManualOverride[]>([]);

  // Step 1 loading feedback
  const [loadingStageText, setLoadingStageText] = useState<string>('');
  const [loadingProgressPct, setLoadingProgressPct] = useState<number | null>(null);

  // Step 2 async flags
  const [isUpdatingSceneSlot, setIsUpdatingSceneSlot] = useState<1 | 2 | null>(null);
  const [isRedetectingSports, setIsRedetectingSports] = useState<boolean>(false);

  // Step 3 processing state
  const [progress, setProgress] = useState<ProcessingProgress>(DEFAULT_PROGRESS);
  const [wakeLockEnabled, setWakeLockEnabled] = useState<boolean>(true);
  const [wakeLockActive, setWakeLockActive] = useState<boolean>(false);
  const [notifyOnComplete, setNotifyOnComplete] = useState<boolean>(false);
  const [notificationPermission, setNotificationPermission] = useState<
    NotificationPermission | 'unsupported'
  >(() => getInitialNotificationPermission());

  // Step 4 result & Pass 1 cache
  const [cachedPass1, setCachedPass1] = useState<Pass1AnalysisCache | null>(null);
  const [pipelineResult, setPipelineResult] = useState<PipelineResult | null>(null);

  // Modals, Errors & Toasts
  const [audioFallbackOpen, setAudioFallbackOpen] = useState<boolean>(false);
  const [trackReviewSummaries, setTrackReviewSummaries] = useState<TrackSummary[] | null>(null);
  const [errorBanner, setErrorBanner] = useState<ErrorBannerState | null>(null);
  const [diagnosticsCopied, setDiagnosticsCopied] = useState<boolean>(false);
  const [toastMessage, setToastMessage] = useState<string | null>(null);

  // Mutable refs for lifecycle management
  const detectorRef = useRef<Deimv2OnnxDetector | null>(null);
  const wakeLockRef = useRef<WakeLockController | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const opfsSessionRef = useRef<OpfsSessionHandle | null>(null);
  const jobLockRef = useRef<ExclusiveJobLockHandle | null>(null);
  const trackReviewResolverRef = useRef<((excluded: Set<number> | null) => void) | null>(null);
  const scene1Ref = useRef<ExtractedScene | null>(null);
  const scene2Ref = useRef<ExtractedScene | null>(null);
  const settingsRef = useRef<MosaicSettings>(settings);
  const sceneChangeReqIdRef = useRef<{ 1: number; 2: number; session: number }>({
    1: 0,
    2: 0,
    session: 0,
  });
  const wakeLockActiveRef = useRef<boolean>(false);
  const toastTimerRef = useRef<number | null>(null);

  scene1Ref.current = scene1;
  scene2Ref.current = scene2;
  settingsRef.current = settings;
  wakeLockActiveRef.current = wakeLockActive;

  const resolvePendingTrackReview = useCallback((excluded: Set<number> | null) => {
    const resolver = trackReviewResolverRef.current;
    trackReviewResolverRef.current = null;
    setTrackReviewSummaries(null);
    resolver?.(excluded);
  }, []);

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastMessage(null);
      toastTimerRef.current = null;
    }, 3600);
  }, []);

  // Safely close superseded or unmounted Scene 1 ImageBitmap AFTER React commits state
  useEffect(() => {
    const bitmap = scene1?.imageBitmap;
    return () => {
      if (bitmap) {
        try {
          bitmap.close();
        } catch {
          // Ignore already-closed bitmap
        }
      }
    };
  }, [scene1?.imageBitmap]);

  // Safely close superseded or unmounted Scene 2 ImageBitmap AFTER React commits state
  useEffect(() => {
    const bitmap = scene2?.imageBitmap;
    return () => {
      if (bitmap) {
        try {
          bitmap.close();
        } catch {
          // Ignore already-closed bitmap
        }
      }
    };
  }, [scene2?.imageBitmap]);

  // Mount: capability detection, orphan OPFS sweep, recoverable checkpoint lookup
  useEffect(() => {
    let cancelled = false;
    wakeLockRef.current = new WakeLockController((active) => {
      setWakeLockActive(active);
    });

    void detectCapabilities().then((caps) => {
      if (!cancelled) {
        setCapabilities(caps);
      }
    });

    void sweepOrphanSessions().catch(() => 0);

    void loadLatestRecoverableCheckpoint()
      .then((cp) => {
        if (!cancelled && cp) {
          setRecoverableCheckpoint(cp);
        }
      })
      .catch(() => undefined);

    return () => {
      cancelled = true;
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      const pendingReview = trackReviewResolverRef.current;
      trackReviewResolverRef.current = null;
      pendingReview?.(null);
      abortControllerRef.current?.abort();
      void wakeLockRef.current?.release();
      void jobLockRef.current?.release();
      const activeSession = opfsSessionRef.current;
      opfsSessionRef.current = null;
      if (activeSession) {
        void deleteCheckpoint(activeSession.jobId).catch(() => undefined);
        void activeSession.cleanup().catch(() => undefined);
      }
      const activeDetector = detectorRef.current;
      detectorRef.current = null;
      void activeDetector?.dispose().catch(() => undefined);
      disposePreviewRenderer();
    };
  }, []);

  // Warn before accidentally closing tab during active processing
  useEffect(() => {
    if (step !== 'PROCESSING') return;
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, [step]);

  const handleToggleTheme = useCallback(() => {
    const nextDark = document.documentElement.classList.toggle('dark');
    setIsDark(nextDark);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute('content', nextDark ? '#171717' : '#FFFFFF');
    }
  }, []);

  const ensureDetectorInitialized = useCallback(async (): Promise<Deimv2OnnxDetector> => {
    if (!detectorRef.current) {
      detectorRef.current = new Deimv2OnnxDetector({
        fetchVerifiedAsset: (assetKey) => fetchVerifiedAsset(assetKey),
      });
    }
    await detectorRef.current.init();
    setActiveInferenceTier(detectorRef.current.getTier());
    return detectorRef.current;
  }, []);

  const prepareScenesForFile = useCallback(
    async (file: File, meta: VideoMetadataSummary, trimToMaxDuration: boolean) => {
      const sessionReqId = ++sceneChangeReqIdRef.current.session;
      sceneChangeReqIdRef.current[1] += 1;
      sceneChangeReqIdRef.current[2] += 1;

      setErrorBanner(null);
      setStep('EXTRACTING_SCENES');
      setLoadingStageText('検出機能を準備しています…');
      setLoadingProgressPct(5);

      try {
        const detector = await ensureDetectorInitialized();
        if (sceneChangeReqIdRef.current.session !== sessionReqId) return;

        setLoadingStageText('確認用の2つの場面を選んでいます…');
        setLoadingProgressPct(12);

        const samples = await extractFilmstripSamples(file, meta, detector, 16, (pct) => {
          if (sceneChangeReqIdRef.current.session === sessionReqId) {
            setLoadingProgressPct(12 + Math.round(pct * 0.72));
          }
        });
        if (sceneChangeReqIdRef.current.session !== sessionReqId) return;

        if (samples.length === 0) {
          throw new AppError('ERR_MEDIA_UNSUPPORTED_FORMAT', {
            userMessage: '動画フレームを抽出できませんでした。MP4形式でお試しください。',
          });
        }

        const effectiveDur = getEffectiveDurationSec(meta, trimToMaxDuration);
        const [rep1, rep2] = selectRepresentativeTwoScenes(samples, effectiveDur);

        setLoadingStageText('プレビュー画像を準備しています…');
        setLoadingProgressPct(88);

        // Extract sequentially to guarantee zero concurrent ONNX session contention
        const frame1 = await extractFrameAtTime(file, meta, rep1.timeSec, detector);
        if (sceneChangeReqIdRef.current.session !== sessionReqId) {
          frame1.imageBitmap.close();
          return;
        }
        let frame2: { imageBitmap: ImageBitmap; detections: ExtractedScene['detections'] };
        try {
          frame2 = await extractFrameAtTime(file, meta, rep2.timeSec, detector);
        } catch (frame2Err) {
          frame1.imageBitmap.close();
          throw frame2Err;
        }
        if (sceneChangeReqIdRef.current.session !== sessionReqId) {
          frame1.imageBitmap.close();
          frame2.imageBitmap.close();
          return;
        }

        const nextScene1: ExtractedScene = {
          slot: 1,
          label: '拡大表示',
          timeSec: rep1.timeSec,
          width: frame1.imageBitmap.width,
          height: frame1.imageBitmap.height,
          imageBitmap: frame1.imageBitmap,
          detections: frame1.detections,
        };
        const nextScene2: ExtractedScene = {
          slot: 2,
          label: '別アングル',
          timeSec: rep2.timeSec,
          width: frame2.imageBitmap.width,
          height: frame2.imageBitmap.height,
          imageBitmap: frame2.imageBitmap,
          detections: frame2.detections,
        };

        setFilmstripSamples(samples);
        setScene1(nextScene1);
        setScene2(nextScene2);
        setSettings(createDefaultSettings(capabilities?.isMobile ?? false, meta, trimToMaxDuration));
        setManualOverrides([]);
        setCachedPass1(null);
        setPipelineResult(null);
        setLoadingProgressPct(100);
        setStep('TUNING');
      } catch (err) {
        if (sceneChangeReqIdRef.current.session !== sessionReqId) return;
        const mapped = getUserErrorMessage(err);
        setErrorBanner({ ...mapped, stage: 'EXTRACTING_SCENES' });
        setStep('IDLE');
      } finally {
        if (sceneChangeReqIdRef.current.session === sessionReqId) {
          setLoadingProgressPct(null);
        }
      }
    },
    [capabilities?.isMobile, ensureDetectorInitialized],
  );

  const handleSelectFile = useCallback(
    async (file: File) => {
      if (isFramed) {
        setErrorBanner(getUserErrorMessage(new AppError('ERR_FRAMED_ENVIRONMENT')));
        return;
      }

      setErrorBanner(null);
      setDiagnosticsCopied(false);
      setStep('VALIDATING');
      setLoadingStageText('動画ファイルを確認しています…');
      setLoadingProgressPct(null);

      try {
        const caps = capabilities ?? (await detectCapabilities());
        if (!capabilities) {
          setCapabilities(caps);
        }

        // 1. Magic bytes, size cap, container bomb & external ref preflight
        await validateMediaFilePreflight(file, {
          isMobile: caps.isMobile,
          deviceMemoryGb: caps.deviceMemoryGb,
        });

        // 2. Container & track probe
        const meta = await probeVideoFile(file);

        // 3. Resolution bomb & duration cap check
        const { needsTrim } = validateVideoDimensionsAndDuration(
          meta.displayWidth,
          meta.displayHeight,
          meta.durationSec,
          true,
        );

        // 4. Browser storage quota pre-check
        const quota = await checkStorageQuota(file.size);
        if (!quota.ok) {
          throw new AppError('ERR_STORAGE_QUOTA_EXCEEDED');
        }

        setSelectedFile(file);
        setVideoMeta(meta);

        if (needsTrim) {
          setStep('DURATION_GUARD');
          return;
        }

        await prepareScenesForFile(file, meta, false);
      } catch (err) {
        const mapped = getUserErrorMessage(err);
        setErrorBanner(mapped);
        setStep('IDLE');
      }
    },
    [capabilities, isFramed, prepareScenesForFile],
  );

  const handleTrimAndContinue = useCallback(() => {
    if (!selectedFile || !videoMeta) return;
    void prepareScenesForFile(selectedFile, videoMeta, true);
  }, [prepareScenesForFile, selectedFile, videoMeta]);

  const handleChooseAnotherFromGuard = useCallback(() => {
    setSelectedFile(null);
    setVideoMeta(null);
    setStep('IDLE');
  }, []);

  const handleChangeSceneTime = useCallback(
    async (slot: 1 | 2, timeSec: number) => {
      if (!selectedFile || !videoMeta) return;
      const reqId = ++sceneChangeReqIdRef.current[slot];
      const sessionReqId = sceneChangeReqIdRef.current.session;
      setIsUpdatingSceneSlot(slot);
      try {
        const detector = await ensureDetectorInitialized();
        const activeSettings = settingsRef.current;
        // Apply current sensitivity & sports tiling when extracting replacement scene frames
        const configuredDetector: HeadDetectorBackend = {
          init: () => detector.init(),
          getTier: () => detector.getTier(),
          dispose: () => detector.dispose(),
          detect: (frame, opts) =>
            detector.detect(frame, {
              ...opts,
              sensitivity: activeSettings.sensitivity,
              enableSportsTiling: activeSettings.enableSportsTiling,
            }),
        };

        const extracted = await extractFrameAtTime(
          selectedFile,
          videoMeta,
          timeSec,
          configuredDetector,
        );

        // Discard and close stale ImageBitmap if a newer request or panic-clear happened
        if (
          sceneChangeReqIdRef.current[slot] !== reqId ||
          sceneChangeReqIdRef.current.session !== sessionReqId
        ) {
          extracted.imageBitmap.close();
          return;
        }

        const nextScene: ExtractedScene = {
          slot,
          label: slot === 1 ? '拡大表示' : '別アングル',
          timeSec,
          width: extracted.imageBitmap.width,
          height: extracted.imageBitmap.height,
          imageBitmap: extracted.imageBitmap,
          detections: extracted.detections,
        };

        // Superseded ImageBitmap is safely closed in useEffect cleanup AFTER React commits state
        if (slot === 1) {
          setScene1(nextScene);
        } else {
          setScene2(nextScene);
        }
      } catch (err) {
        if (
          sceneChangeReqIdRef.current[slot] === reqId &&
          sceneChangeReqIdRef.current.session === sessionReqId
        ) {
          setErrorBanner(getUserErrorMessage(err));
        }
      } finally {
        if (sceneChangeReqIdRef.current[slot] === reqId) {
          setIsUpdatingSceneSlot(null);
        }
      }
    },
    [ensureDetectorInitialized, selectedFile, videoMeta],
  );

  const handleAutoReselectScene = useCallback(
    (slot: 1 | 2) => {
      if (filmstripSamples.length === 0) return;
      const currentScene = slot === 1 ? scene1Ref.current : scene2Ref.current;
      const otherScene = slot === 1 ? scene2Ref.current : scene1Ref.current;

      // Pick a distinct sample (preferring frames with detected heads)
      const candidates = filmstripSamples.filter(
        (s) =>
          (!currentScene || Math.abs(s.timeSec - currentScene.timeSec) > 1.2) &&
          (!otherScene || Math.abs(s.timeSec - otherScene.timeSec) > 1.2),
      );
      const pool = candidates.length > 0 ? candidates : filmstripSamples;
      const withHeads = pool.filter((s) => s.headCount > 0);
      const targetPool = withHeads.length > 0 ? withHeads : pool;
      const picked = targetPool[Math.floor(Math.random() * targetPool.length)];
      if (picked) {
        void handleChangeSceneTime(slot, picked.timeSec);
      }
    },
    [filmstripSamples, handleChangeSceneTime],
  );

  const reanalyzeScenesWithSettings = useCallback(
    async (
      sensitivity: MosaicSettings['sensitivity'],
      enableSportsTiling: boolean,
      toastText?: string,
    ) => {
      const current1 = scene1Ref.current;
      const current2 = scene2Ref.current;
      if (!current1 || !current2) return;

      const sessionReqId = sceneChangeReqIdRef.current.session;
      setIsRedetectingSports(true);
      try {
        const detector = await ensureDetectorInitialized();

        const detectBitmap = async (scene: ExtractedScene): Promise<ExtractedScene> => {
          const maxEdge = 640;
          const scale = Math.min(1, maxEdge / Math.max(scene.width, scene.height));
          const w = Math.max(2, Math.round(scene.width * scale));
          const h = Math.max(2, Math.round(scene.height * scale));
          const canvas = document.createElement('canvas');
          canvas.width = w;
          canvas.height = h;
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) return scene;
          ctx.drawImage(scene.imageBitmap, 0, 0, w, h);
          const imgData = ctx.getImageData(0, 0, w, h);
          const dets = await detector.detect(
            { rgba: imgData.data, width: w, height: h },
            {
              sensitivity,
              enableSportsTiling,
              computeColorHistograms: false,
            },
          );
          return { ...scene, detections: dets };
        };

        const updated1 = await detectBitmap(current1);
        if (sceneChangeReqIdRef.current.session !== sessionReqId) return;
        const updated2 = await detectBitmap(current2);
        if (sceneChangeReqIdRef.current.session !== sessionReqId) return;
        setScene1(updated1);
        setScene2(updated2);
        if (toastText) {
          showToast(toastText);
        }
      } catch (err) {
        if (sceneChangeReqIdRef.current.session === sessionReqId) {
          setErrorBanner({ ...getUserErrorMessage(err), stage: 'TUNING_REDETECT' });
        }
      } finally {
        setIsRedetectingSports(false);
      }
    },
    [ensureDetectorInitialized, showToast],
  );

  const handleSwitchToSportsMode = useCallback(async () => {
    setSettings((prev) => ({
      ...prev,
      sensitivity: 'sports_high',
      enableSportsTiling: true,
      scalePct: Math.max(prev.scalePct, 145),
    }));
    await reanalyzeScenesWithSettings(
      'sports_high',
      true,
      'スポーツ・高感度モードで再検出しました。',
    );
  }, [reanalyzeScenesWithSettings]);

  const handleAddManualOverride = useCallback(
    (override: ManualOverride) => {
      setManualOverrides((prev) => [...prev, override]);
      showToast(
        override.action === 'exclude'
          ? '除外枠（追従）を追加しました。'
          : '手動モザイク枠を追加しました。',
      );
    },
    [showToast],
  );

  const handleToggleOverrideScope = useCallback(
    (id: string, fullVideo: boolean) => {
      if (!videoMeta) return;
      const effectiveDur = getEffectiveDurationSec(videoMeta, settings.trimToMaxDuration);
      setManualOverrides((prev) =>
        prev.map((ov) => {
          if (ov.id !== id) return ov;
          if (fullVideo) {
            return { ...ov, startSec: 0, endSec: effectiveDur };
          }
          const mid = (ov.startSec + ov.endSec) * 0.5;
          const anchor =
            scene1Ref.current && Math.abs(scene1Ref.current.timeSec - mid) < 5
              ? scene1Ref.current.timeSec
              : scene2Ref.current?.timeSec ?? mid;
          return {
            ...ov,
            startSec: Number(Math.max(0, anchor - 3).toFixed(2)),
            endSec: Number(Math.min(effectiveDur, anchor + 3).toFixed(2)),
          };
        }),
      );
    },
    [settings.trimToMaxDuration, videoMeta],
  );

  const handleRemoveManualOverride = useCallback((id: string) => {
    setManualOverrides((prev) => prev.filter((ov) => ov.id !== id));
  }, []);

  const handleToggleWakeLock = useCallback(() => {
    setWakeLockEnabled((prev) => {
      const next = !prev;
      if (step === 'PROCESSING') {
        if (next) {
          void wakeLockRef.current?.acquire();
        } else {
          void wakeLockRef.current?.release();
        }
      }
      return next;
    });
  }, [step]);

  const handleToggleNotify = useCallback(async () => {
    if (typeof Notification === 'undefined') {
      setNotificationPermission('unsupported');
      return;
    }
    if (notifyOnComplete) {
      setNotifyOnComplete(false);
      return;
    }
    if (Notification.permission === 'granted') {
      setNotificationPermission('granted');
      setNotifyOnComplete(true);
      return;
    }
    if (Notification.permission === 'denied') {
      setNotificationPermission('denied');
      return;
    }
    try {
      const result = await Notification.requestPermission();
      setNotificationPermission(result);
      if (result === 'granted') {
        setNotifyOnComplete(true);
        showToast('完了通知を有効にしました。');
      }
    } catch {
      setNotifyOnComplete(false);
    }
  }, [notifyOnComplete, showToast]);

  const startProcessingPipeline = useCallback(
    async (settingsOverride?: MosaicSettings) => {
      if (!selectedFile || !videoMeta) return;
      const runSettings = settingsOverride ?? settings;
      if (settingsOverride) {
        setSettings(settingsOverride);
      }

      setErrorBanner(null);
      setAudioFallbackOpen(false);

      const caps = capabilities ?? (await detectCapabilities());
      if (!capabilities) {
        setCapabilities(caps);
      }

      // 1. Cross-tab exclusive Web Lock
      let lockHandle: ExclusiveJobLockHandle;
      try {
        lockHandle = await acquireExclusiveJobLock();
        jobLockRef.current = lockHandle;
      } catch (err) {
        setErrorBanner(getUserErrorMessage(err));
        return;
      }

      // 2. AbortController & OPFS ephemeral session
      const controller = new AbortController();
      abortControllerRef.current = controller;

      let session: OpfsSessionHandle | null = null;
      if (caps.opfsSupported) {
        try {
          session = await createSession();
          opfsSessionRef.current = session;
        } catch {
          session = null;
        }
      }
      const jobId = session?.jobId ?? `job-${Date.now()}`;

      const effectiveDur = getEffectiveDurationSec(videoMeta, runSettings.trimToMaxDuration);
      const totalSegments = Math.max(
        1,
        Math.ceil(Math.max(0.1, effectiveDur) / CHECKPOINT_CONFIG.SEGMENT_DURATION_SEC),
      );

      setProgress({
        ...DEFAULT_PROGRESS,
        totalSegments,
        inferenceTier: activeInferenceTier ?? caps.recommendedInferenceTier,
        videoTier: caps.webCodecsVideoSupported ? 'webcodecs-hw' : 'video-element-fallback',
        wakeLockActive: wakeLockActiveRef.current,
      });
      setStep('PROCESSING');
      let latestPipelineStage: ProcessingProgress['stage'] = 'preparing';

      // 3. Acquire Screen Wake Lock if user kept it enabled
      if (wakeLockEnabled && wakeLockRef.current?.isSupported()) {
        await wakeLockRef.current.acquire();
      }

      try {
        const detector = await ensureDetectorInitialized();

        const result = await runFullAutoMosaicPipeline({
          file: selectedFile,
          meta: videoMeta,
          settings: runSettings,
          detector,
          capabilities: caps,
          manualOverrides,
          cachedPass1,
          disposeDetectorAfterPass1: false,
          signal: controller.signal,
          wakeLockActive: wakeLockActiveRef.current,
          onProgress: (p) => {
            latestPipelineStage = p.stage;
            setProgress({
              ...p,
              wakeLockActive: wakeLockActiveRef.current,
            });
          },
          onCheckpoint: (ev) => {
            const now = Date.now();
            const cp: JobCheckpoint = {
              jobId,
              fileName: videoMeta.fileName,
              fileSize: videoMeta.fileSize,
              durationSec: effectiveDur,
              settings: runSettings,
              stage: ev.stage,
              completedPass1Sec: ev.stage === 'pass1' ? ev.completedSec : effectiveDur,
              completedPass2Segments: ev.stage === 'pass2' ? ev.completedSegments : 0,
              totalSegments: ev.totalSegments,
              updatedAt: now,
              expiresAt: now + CHECKPOINT_CONFIG.SESSION_TTL_MS,
            };
            void saveCheckpoint(cp).catch(() => undefined);
            void session?.markRecoverable().catch(() => undefined);
          },
          onReviewTracks: (summaries) =>
            new Promise<Set<number> | null>((resolve) => {
              if (controller.signal.aborted) {
                resolve(null);
                return;
              }
              trackReviewResolverRef.current = resolve;
              setTrackReviewSummaries(summaries);
            }),
        });

        // Cleanup ephemeral session & checkpoint upon verified success
        await deleteCheckpoint(jobId).catch(() => undefined);
        if (session) {
          await session.cleanup().catch(() => undefined);
          opfsSessionRef.current = null;
        }
        setRecoverableCheckpoint(null);
        setCachedPass1(result.pass1Cache);
        setPipelineResult(result);
        setStep('COMPLETED');

        // Opt-in browser completion notification (only when backgrounded)
        if (
          notifyOnComplete &&
          typeof Notification !== 'undefined' &&
          Notification.permission === 'granted' &&
          document.visibilityState === 'hidden'
        ) {
          try {
            new Notification('FaceMosaic: モザイク処理が完了しました', {
              body: 'タブに戻って安全なMP4を保存できます。',
            });
          } catch {
            // Ignore notification errors in restricted contexts
          }
        }
      } catch (err) {
        // Always clean up ephemeral OPFS session, release its Web Lock, and remove non-resumable checkpoints
        await deleteCheckpoint(jobId).catch(() => undefined);
        if (session) {
          await session.cleanup().catch(() => undefined);
          if (opfsSessionRef.current === session) {
            opfsSessionRef.current = null;
          }
        }

        if (err instanceof AppError && err.code === 'ERR_CANCELLED') {
          setStep('TUNING');
          showToast('処理を中止しました。');
        } else if (err instanceof AppError && err.code === 'ERR_AUDIO_TRANSCODE_UNAVAILABLE') {
          setStep('TUNING');
          setAudioFallbackOpen(true);
        } else {
          setErrorBanner({
            ...getUserErrorMessage(err),
            stage: `PROCESSING:${latestPipelineStage}`,
          });
          setStep(scene1Ref.current && scene2Ref.current ? 'TUNING' : 'IDLE');
        }
      } finally {
        resolvePendingTrackReview(null);
        abortControllerRef.current = null;
        await wakeLockRef.current?.release().catch(() => undefined);
        await lockHandle.release().catch(() => undefined);
        if (jobLockRef.current === lockHandle) {
          jobLockRef.current = null;
        }
      }
    },
    [
      activeInferenceTier,
      cachedPass1,
      capabilities,
      ensureDetectorInitialized,
      manualOverrides,
      notifyOnComplete,
      resolvePendingTrackReview,
      selectedFile,
      settings,
      showToast,
      videoMeta,
      wakeLockEnabled,
    ],
  );

  const handleCancelProcessing = useCallback(() => {
    resolvePendingTrackReview(null);
    abortControllerRef.current?.abort();
  }, [resolvePendingTrackReview]);

  const handleContinueWithoutAudio = useCallback(() => {
    setAudioFallbackOpen(false);
    const updated: MosaicSettings = { ...settings, keepAudio: false };
    void startProcessingPipeline(updated);
  }, [settings, startProcessingPipeline]);

  const handleRetuneWithCache = useCallback(
    (focusTimeSec?: number) => {
      setStep('TUNING');
      if (typeof focusTimeSec === 'number') {
        void handleChangeSceneTime(2, focusTimeSec);
        showToast('要確認シーンをシーン2に読み込みました。調整後、AI解析キャッシュ再利用で高速に再書き出しできます。');
      } else {
        showToast('AI解析キャッシュを保持しています。調整後は高速に再書き出しできます。');
      }
    },
    [handleChangeSceneTime, showToast],
  );

  const handlePanicClear = useCallback(async () => {
    sceneChangeReqIdRef.current.session += 1;
    sceneChangeReqIdRef.current[1] += 1;
    sceneChangeReqIdRef.current[2] += 1;

    resolvePendingTrackReview(null);
    abortControllerRef.current?.abort();
    await wakeLockRef.current?.release().catch(() => undefined);

    const activeSession = opfsSessionRef.current;
    opfsSessionRef.current = null;
    await activeSession?.cleanup().catch(() => undefined);

    await wipeAllSessions().catch(() => undefined);
    await clearAllCheckpoints().catch(() => undefined);

    const activeDetector = detectorRef.current;
    detectorRef.current = null;
    await activeDetector?.dispose().catch(() => undefined);
    setActiveInferenceTier(null);

    setScene1(null);
    setScene2(null);
    disposePreviewRenderer();
    setRecoverableCheckpoint(null);
    setSelectedFile(null);
    setVideoMeta(null);
    setFilmstripSamples([]);
    setManualOverrides([]);
    setCachedPass1(null);
    setPipelineResult(null);
    setAudioFallbackOpen(false);
    setErrorBanner(null);
    setStep('IDLE');
    showToast('端末内の一時データを完全に消去しました。');
  }, [resolvePendingTrackReview, showToast]);

  const handleDismissCheckpoint = useCallback(async () => {
    await wipeAllSessions().catch(() => undefined);
    await clearAllCheckpoints().catch(() => undefined);
    setRecoverableCheckpoint(null);
    showToast('前回の未完了ジョブの一時データを削除しました。');
  }, [showToast]);

  const handleCopySafeDiagnostics = useCallback(async () => {
    if (!errorBanner) return;
    const diag = buildSafeDiagnostics(
      errorBanner.code,
      capabilities,
      activeInferenceTier ?? undefined,
      { stage: errorBanner.stage, errorHint: errorBanner.hint },
    );
    try {
      await navigator.clipboard.writeText(JSON.stringify(diag, null, 2));
      setDiagnosticsCopied(true);
      window.setTimeout(() => setDiagnosticsCopied(false), 2500);
    } catch {
      showToast('クリップボードへのコピーに失敗しました。');
    }
  }, [activeInferenceTier, capabilities, errorBanner, showToast]);

  const canReusePass1Now = Boolean(
    cachedPass1 &&
      selectedFile &&
      cachedPass1.sensitivity === settings.sensitivity &&
      cachedPass1.enableSportsTiling === settings.enableSportsTiling &&
      cachedPass1.trimToMaxDuration === settings.trimToMaxDuration,
  );

  return (
    <div className="flex min-h-[100dvh] flex-col bg-[#F5F6F8] text-neutral-900 dark:bg-neutral-950 dark:text-neutral-100">
      <HeaderBar
        step={step}
        capabilities={capabilities}
        activeInferenceTier={activeInferenceTier}
        isDark={isDark}
        onToggleTheme={handleToggleTheme}
        onPanicClear={handlePanicClear}
        isProcessing={step === 'PROCESSING'}
      />

      {/* Global Sanitized Error Banner */}
      {errorBanner && (
        <div className="mx-auto mt-3 w-full max-w-4xl px-4">
          <div
            role="alert"
            className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-3.5 text-xs dark:border-red-900 dark:bg-red-950/40 sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle
                className="mt-0.5 h-4 w-4 shrink-0 text-red-600 dark:text-red-400"
                aria-hidden="true"
              />
              <div>
                <p className="font-semibold text-red-900 dark:text-red-100">{errorBanner.message}</p>
                <p className="mt-0.5 font-mono text-[11px] text-red-700 dark:text-red-300">
                  コード: {errorBanner.code}
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => void handleCopySafeDiagnostics()}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-red-200 bg-white px-3 font-medium text-red-800 hover:bg-red-50 dark:border-red-800 dark:bg-neutral-900 dark:text-red-200"
              >
                {diagnosticsCopied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-green-600" aria-hidden="true" />
                    コピーしました
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    詳細コードをコピー
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => setErrorBanner(null)}
                aria-label="閉じる"
                className="inline-flex min-h-[38px] min-w-[38px] items-center justify-center rounded-lg text-red-700 hover:bg-red-100 dark:text-red-300 dark:hover:bg-red-900/40"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main Step Router */}
      <main className="flex flex-1 flex-col">
        {(step === 'IDLE' ||
          step === 'VALIDATING' ||
          step === 'DURATION_GUARD' ||
          step === 'EXTRACTING_SCENES') && (
          <VideoDropzone
            onSelectFile={(f) => void handleSelectFile(f)}
            capabilities={capabilities}
            recoverableCheckpoint={recoverableCheckpoint}
            onDismissCheckpoint={handleDismissCheckpoint}
            isLoading={step === 'VALIDATING' || step === 'EXTRACTING_SCENES'}
            loadingStageText={loadingStageText}
            loadingProgressPct={loadingProgressPct}
            isFramed={isFramed}
          />
        )}

        {step === 'TUNING' && videoMeta && scene1 && scene2 && (
          <DualSceneTuner
            meta={videoMeta}
            scene1={scene1}
            scene2={scene2}
            filmstripSamples={filmstripSamples}
            settings={settings}
            manualOverrides={manualOverrides}
            capabilities={capabilities}
            activeInferenceTier={activeInferenceTier}
            hasPass1Cache={canReusePass1Now}
            isUpdatingSceneSlot={isUpdatingSceneSlot}
            isRedetectingSports={isRedetectingSports}
            onChangeSettings={setSettings}
            onAddManualOverride={handleAddManualOverride}
            onToggleOverrideScope={handleToggleOverrideScope}
            onRemoveManualOverride={handleRemoveManualOverride}
            onChangeSceneTime={(slot, t) => void handleChangeSceneTime(slot, t)}
            onAutoReselectScene={handleAutoReselectScene}
            onSwitchToSportsMode={() => void handleSwitchToSportsMode()}
            onReanalyzeScenes={(sensitivity, enableSportsTiling) =>
              void reanalyzeScenesWithSettings(
                sensitivity,
                enableSportsTiling,
                sensitivity === 'sports_high'
                  ? 'スポーツ・高感度モードで2シーンを再検出しました。'
                  : undefined,
              )
            }
            onStartProcessing={() => void startProcessingPipeline()}
            onBackToUpload={() => void handlePanicClear()}
          />
        )}

        {step === 'PROCESSING' && videoMeta && (
          <ProcessingView
            fileName={videoMeta.fileName}
            progress={progress}
            capabilities={capabilities}
            wakeLockEnabled={wakeLockEnabled}
            wakeLockActive={wakeLockActive}
            notifyOnComplete={notifyOnComplete}
            notificationPermission={notificationPermission}
            onToggleWakeLock={handleToggleWakeLock}
            onToggleNotify={handleToggleNotify}
            onCancel={handleCancelProcessing}
          />
        )}

        {step === 'COMPLETED' && pipelineResult && videoMeta && (
          <ExportResultView
            originalFileName={videoMeta.fileName}
            result={pipelineResult}
            capabilities={capabilities}
            onRetuneWithCache={handleRetuneWithCache}
            onProcessAnother={handlePanicClear}
          />
        )}
      </main>

      {/* Modals */}
      {step === 'DURATION_GUARD' && videoMeta && (
        <DurationGuardModal
          fileName={videoMeta.fileName}
          durationSec={videoMeta.durationSec}
          onTrimAndContinue={handleTrimAndContinue}
          onChooseAnother={handleChooseAnotherFromGuard}
        />
      )}

      {audioFallbackOpen && (
        <AudioFallbackModal
          audioCodec={videoMeta?.audioCodec}
          onContinueWithoutAudio={handleContinueWithoutAudio}
          onCancel={() => setAudioFallbackOpen(false)}
        />
      )}

      {trackReviewSummaries !== null && (
        <TrackReviewModal
          summaries={trackReviewSummaries}
          onConfirm={(excluded) => resolvePendingTrackReview(excluded)}
          onCancel={() => resolvePendingTrackReview(null)}
        />
      )}

      {/* Subtle Bottom-Center Toast */}
      {toastMessage && (
        <div
          role="status"
          aria-live="polite"
          className="pointer-events-none fixed bottom-20 left-1/2 z-50 -translate-x-1/2 px-4 lg:bottom-6"
        >
          <div className="rounded-lg bg-neutral-900 px-4 py-2.5 text-xs font-medium text-white shadow-md dark:bg-neutral-100 dark:text-neutral-900">
            {toastMessage}
          </div>
        </div>
      )}
    </div>
  );
}
