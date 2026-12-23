// Keeps the app on the phone so it opens with no signal. The model itself is stored separately by reader.js.
const CACHE = 'lip-reader-3';
const FILES = ['./', 'reader.js', 'decode.js', 'tokens.json', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png',
  'atkinson-hyperlegible-latin-400-normal.woff2', 'atkinson-hyperlegible-latin-700-normal.woff2',
  'ort/ort.wasm.min.mjs', 'ort/ort-wasm-simd-threaded.mjs', 'ort/ort-wasm-simd-threaded.wasm',
  'face/face_mesh.js', 'face/face_mesh.binarypb', 'face/face_mesh_solution_packed_assets.data', 'face/face_mesh_solution_packed_assets_loader.js',
  'face/face_mesh_solution_simd_wasm_bin.js', 'face/face_mesh_solution_simd_wasm_bin.data', 'face/face_mesh_solution_simd_wasm_bin.wasm'];
addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.map(f => new Request(f, {cache: 'reload'})))).then(() => skipWaiting())));
addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n !== CACHE).map(n => caches.delete(n)))).then(() => clients.claim())));

/** These headers let the model use more than one processor core. */
function open(r) {
  if (!r || r.type === 'opaque' || !r.status) return r;
  const h = new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(r.body, {status: r.status, statusText: r.statusText, headers: h});
}
addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  e.respondWith((async () => {
    const c = await caches.open(CACHE), key = e.request.mode === 'navigate' ? './' : e.request;
    if (e.request.mode === 'navigate') {       // newest page when online, saved page when not
      try {
        const r = await Promise.race([fetch(e.request), new Promise((_, no) => setTimeout(no, 2500))]);
        if (r.ok) return open(r);
      } catch {}
    }
    return open(await c.match(key, {ignoreSearch: true}) || await fetch(e.request));
  })());
});
