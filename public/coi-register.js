/* Audited minimal Cross-Origin Isolation registration script (no inline scripts for strict CSP) */
(function registerCoi() {
  if (typeof window === 'undefined') return;
  // Clickjacking defense when HTTP frame-ancestors is unavailable (GitHub Pages)
  let isFramed = false;
  try {
    isFramed = window.top !== window.self;
  } catch {
    isFramed = true;
  }
  if (isFramed) {
    window.__FACEMOSAIC_FRAMED__ = true;
    return;
  }
  if (window.crossOriginIsolated) return;
  if (!window.isSecureContext || !('serviceWorker' in navigator)) return;

  const RELOAD_KEY = 'facemosaic_coi_reloaded_v1';

  function tryReloadOnce() {
    try {
      if (!sessionStorage.getItem(RELOAD_KEY)) {
        sessionStorage.setItem(RELOAD_KEY, '1');
        window.location.reload();
      }
    } catch {
      // Storage blocked (strict privacy mode): skip reload to avoid infinite reload loops
    }
  }

  navigator.serviceWorker
    .register('./coi-sw.js', { scope: './' })
    .then((registration) => {
      if (registration.active && !navigator.serviceWorker.controller) {
        tryReloadOnce();
        return;
      }
      const installing = registration.installing || registration.waiting;
      if (installing) {
        installing.addEventListener('statechange', () => {
          if (installing.state === 'activated' && !window.crossOriginIsolated) {
            tryReloadOnce();
          }
        });
      }
    })
    .catch(() => {
      // Graceful degradation: WebGPU and WebCodecs work without SharedArrayBuffer
    });
})();
