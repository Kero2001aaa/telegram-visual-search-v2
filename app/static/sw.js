const CACHE = 'tvs-shell-v2.1.8';
const MODEL_CACHE = 'tvs-models-v2.0.1';
const MODEL_PATH = '/static/models/fashionclip/vision_model.onnx';
const CORE = ['/', '/static/style.css', '/static/icon.svg', '/static/manifest.webmanifest', '/static/app.bundle.js'];
self.addEventListener('install', (event) => { self.skipWaiting(); event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(CORE))); });
self.addEventListener('activate', (event) => event.waitUntil((async () => {
  const keys = await caches.keys();
  // CacheStorage is shared with Transformers.js. Only rotate the PWA shell;
  // never delete model caches when an app shell version changes.
  const oldShellCaches = keys.filter((key) => key.startsWith('tvs-shell-') && key !== CACHE);
  await Promise.all(oldShellCaches.map((key) => caches.delete(key)));
  await self.clients.claim();
})()));
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.pathname.includes('/api/')) return;
  if (url.origin === self.location.origin && url.pathname === MODEL_PATH) {
    event.respondWith(caches.open(MODEL_CACHE).then(async (cache) => {
      const saved = await cache.match(MODEL_PATH);
      return saved || fetch(event.request);
    }));
    return;
  }
  if (url.pathname.endsWith('.onnx')) return;
  event.respondWith(fetch(event.request).then((response) => {
    if (response.ok && url.origin === self.location.origin) {
      const copy = response.clone(); caches.open(CACHE).then((cache) => cache.put(event.request, copy));
    }
    return response;
  }).catch(() => caches.match(event.request)));
});
