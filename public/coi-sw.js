/* Audited minimal Service Worker:
 * 1) Injects COOP: same-origin, COEP: require-corp, CORP: same-origin for same-origin assets
 * 2) Cache-First ONLY for immutable hashed/versioned (?v=...) static assets & models
 * 3) Network-First for un-hashed shell files so updates never trigger stale integrity mismatches
 * 4) NEVER caches user video/media data
 */
const CACHE_NAME = 'facemosaic-static-v2';
const IMMUTABLE_HASH_RE = /-[a-zA-Z0-9_-]{8}\.(?:js|css|svg|png)$/;
const STATIC_EXT_RE = /\.(?:onnx|wasm|mjs|js|css|svg|png|webmanifest)$/i;
const NULL_BODY_STATUSES = new Set([204, 205, 304]);

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

function withIsolationHeaders(response) {
  if (!response || response.status === 0 || response.type === 'opaque') {
    return response;
  }
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  headers.set('X-Content-Type-Options', 'nosniff');
  const body = NULL_BODY_STATUSES.has(response.status) ? null : response.body;
  return new Response(body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }

  // Strictly scope to same-origin requests within SW scope; never touch blob:/data:/external origins
  if (url.origin !== self.location.origin) return;
  if (!url.href.startsWith(self.registration.scope)) return;
  if (url.pathname.endsWith('coi-sw.js')) return;

  const isStaticAsset = STATIC_EXT_RE.test(url.pathname);
  const isImmutableVersioned =
    isStaticAsset && (url.searchParams.has('v') || IMMUTABLE_HASH_RE.test(url.pathname));

  event.respondWith(
    (async () => {
      if (isImmutableVersioned) {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(req);
        if (cached) {
          return withIsolationHeaders(cached);
        }
        const net = await fetch(req);
        if (net.ok && net.status === 200) {
          cache.put(req, net.clone()).catch(() => {});
        }
        return withIsolationHeaders(net);
      }

      if (isStaticAsset) {
        // Network-First for un-hashed static assets (coi-register.js, manifest, ORT helper mjs)
        const cache = await caches.open(CACHE_NAME);
        try {
          const net = await fetch(req);
          if (net.ok && net.status === 200) {
            cache.put(req, net.clone()).catch(() => {});
          }
          return withIsolationHeaders(net);
        } catch {
          const cached = await cache.match(req);
          if (cached) {
            return withIsolationHeaders(cached);
          }
          throw new Error('Offline and uncached');
        }
      }

      const net = await fetch(req);
      return withIsolationHeaders(net);
    })(),
  );
});
