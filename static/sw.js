/* ═══════════════════════════════════════════════════════
   RoomScan Service Worker  —  Network-First strategy
   ───────────────────────────────────────────────────────
   Design decisions (each avoids breaking the app):

   1.  POST /detect  is NEVER intercepted.  The YOLO backend
       must always hit the live Flask server — caching a
       detection response would silently return stale objects.

   2.  CDN assets (three.js, exifr) are cache-first after first
       load — they are versioned by URL so stale is safe.

   3.  App pages (/, /ar) are network-first with a cache
       fallback so the examiner can open the app while
       cloudflared is starting up (offline grace period).

   4.  Cache is versioned (CACHE_NAME).  On every SW update
       the old cache is deleted in 'activate' so stale HTML
       never serves from cache after a deploy.
════════════════════════════════════════════════════════ */
const CACHE_NAME = 'roomscan-v2';

/* Pages to pre-cache on install so they load instantly */
const PRECACHE_URLS = ['/', '/ar'];

/* CDN prefixes that are safe to cache aggressively */
const CDN_ORIGINS = [
  'fonts.googleapis.com',
  'fonts.gstatic.com',
  'cdnjs.cloudflare.com',
  'cdn.jsdelivr.net'
];

/* ── INSTALL: pre-cache app shell ── */
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())   /* activate immediately, don't wait for old tabs to close */
  );
});

/* ── ACTIVATE: purge stale caches ── */
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys
          .filter(key => key !== CACHE_NAME)
          .map(key => caches.delete(key))
      ))
      .then(() => self.clients.claim())  /* take control of open tabs instantly */
  );
});

/* ── FETCH: routing strategy ── */
self.addEventListener('fetch', event => {
  const req = event.request;
  const url = new URL(req.url);

  /* 1 — Never intercept non-GET requests (POST /detect etc.) */
  if (req.method !== 'GET') return;

  /* 2 — Never intercept the YOLO detect endpoint even if somehow GET */
  if (url.pathname.startsWith('/detect')) return;

  /* 3 — CDN assets: cache-first (they never change at same URL) */
  if (CDN_ORIGINS.some(origin => url.hostname.includes(origin))) {
    event.respondWith(
      caches.match(req).then(cached => cached || fetch(req).then(resp => {
        const clone = resp.clone();
        caches.open(CACHE_NAME).then(c => c.put(req, clone));
        return resp;
      }))
    );
    return;
  }

  /* 4 — App pages: network-first, fall back to cache */
  event.respondWith(
    fetch(req)
      .then(resp => {
        /* Cache a fresh copy on every successful network hit */
        const clone = resp.clone();
        caches.open(CACHE_NAME).then(c => c.put(req, clone));
        return resp;
      })
      .catch(() => caches.match(req))   /* offline fallback */
  );
});
