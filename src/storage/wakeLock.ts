/**
 * Screen Wake Lock controller with automatic re-acquisition on `visibilitychange`.
 */
export class WakeLockController {
  private sentinel: WakeLockSentinel | null = null;
  private shouldHold = false;
  private readonly onStateChange?: (active: boolean) => void;
  private readonly handleVisibilityChange: () => void;
  private readonly handleSentinelRelease: () => void;

  constructor(onStateChange?: (active: boolean) => void) {
    this.onStateChange = onStateChange;

    this.handleSentinelRelease = () => {
      this.sentinel = null;
      this.onStateChange?.(false);
    };

    this.handleVisibilityChange = () => {
      if (
        this.shouldHold &&
        typeof document !== 'undefined' &&
        document.visibilityState === 'visible' &&
        !this.sentinel
      ) {
        void this.requestSentinel();
      }
    };
  }

  public isSupported(): boolean {
    return typeof navigator !== 'undefined' && 'wakeLock' in navigator && Boolean(navigator.wakeLock);
  }

  public isActive(): boolean {
    return this.sentinel !== null && !this.sentinel.released;
  }

  public async acquire(): Promise<boolean> {
    this.shouldHold = true;
    if (!this.isSupported()) {
      return false;
    }

    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }

    return this.requestSentinel();
  }

  public async release(): Promise<void> {
    this.shouldHold = false;

    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }

    const current = this.sentinel;
    this.sentinel = null;
    if (current) {
      current.removeEventListener('release', this.handleSentinelRelease);
      try {
        await current.release();
      } catch {
        // Ignore release errors if sentinel was already released by the browser
      }
    }
    this.onStateChange?.(false);
  }

  private async requestSentinel(): Promise<boolean> {
    if (!this.isSupported() || !this.shouldHold) {
      return false;
    }
    if (this.sentinel && !this.sentinel.released) {
      return true;
    }

    try {
      const sentinel = await navigator.wakeLock.request('screen');
      if (!this.shouldHold) {
        await sentinel.release();
        return false;
      }
      this.sentinel = sentinel;
      sentinel.addEventListener('release', this.handleSentinelRelease, { once: true });
      this.onStateChange?.(true);
      return true;
    } catch {
      this.sentinel = null;
      this.onStateChange?.(false);
      return false;
    }
  }
}
