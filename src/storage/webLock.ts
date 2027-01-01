import { AppError } from '../types/errors';

const EXCLUSIVE_JOB_LOCK_NAME = 'facemosaic-exclusive-job-lock';

export interface ExclusiveJobLockHandle {
  readonly lockName: string;
  readonly isHeld: boolean;
  release(): Promise<void>;
}

/**
 * Acquires a cross-tab exclusive Web Lock (`ifAvailable: true`) to prevent
 * concurrent GPU/WebCodecs jobs from colliding across browser tabs.
 * Throws `AppError('ERR_TAB_LOCK_CONFLICT')` immediately if another tab holds the lock.
 */
export async function acquireExclusiveJobLock(
  onRelease?: () => void,
): Promise<ExclusiveJobLockHandle> {
  if (typeof navigator === 'undefined' || !navigator.locks) {
    let held = true;
    return {
      lockName: EXCLUSIVE_JOB_LOCK_NAME,
      get isHeld(): boolean {
        return held;
      },
      async release(): Promise<void> {
        if (!held) {
          return;
        }
        held = false;
        onRelease?.();
      },
    };
  }

  return new Promise<ExclusiveJobLockHandle>((resolveAcquire, rejectAcquire) => {
    let held = false;
    let releaseDeferred: (() => void) | null = null;
    let released = false;

    const lockPromise = navigator.locks.request(
      EXCLUSIVE_JOB_LOCK_NAME,
      { mode: 'exclusive', ifAvailable: true },
      (lock) => {
        if (lock === null) {
          rejectAcquire(new AppError('ERR_TAB_LOCK_CONFLICT'));
          return undefined;
        }

        held = true;
        const holdPromise = new Promise<void>((resolveHold) => {
          releaseDeferred = resolveHold;
        });

        const handle: ExclusiveJobLockHandle = {
          lockName: EXCLUSIVE_JOB_LOCK_NAME,
          get isHeld(): boolean {
            return held;
          },
          async release(): Promise<void> {
            if (released) {
              return;
            }
            released = true;
            held = false;
            releaseDeferred?.();
            releaseDeferred = null;
            try {
              await lockPromise;
            } finally {
              onRelease?.();
            }
          },
        };

        resolveAcquire(handle);
        return holdPromise;
      },
    );

    lockPromise.catch((err: unknown) => {
      if (!held) {
        rejectAcquire(err);
      }
    });
  });
}
