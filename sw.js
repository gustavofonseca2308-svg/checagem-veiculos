// Checagem de Veículos – funciona offline. Altere VERSAO a cada publicação.
const VERSAO = "cv-2026-11-30c";
const ARQUIVOS = ["./", "index.html", "demo.html", "manifest.webmanifest", "icon-192.png", "icon-512.png",
  "visao.js", "classes.json", "models/veiculo.onnx", "models/rodas-placa.onnx.parte1", "models/rodas-placa.onnx.parte2", "models/rodas-placa.onnx.parte3", "models/rodas-placa.onnx.parte4", "models/placa-ocr.onnx.parte1", "models/placa-ocr.onnx.parte2", "ort/ort-wasm-simd-threaded.wasm.parte1", "ort/ort-wasm-simd-threaded.wasm.parte2", "ort/ort-wasm-simd-threaded.wasm.parte3", "ort/ort-wasm-simd-threaded.wasm.parte4", "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.mjs"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSAO).then(c => c.addAll(ARQUIVOS)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSAO).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
// Abre do cache (instantâneo e offline) e atualiza em segundo plano quando houver internet.
self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== location.origin) return;
  e.respondWith(caches.open(VERSAO).then(async c => {
    const hit = await c.match(req, {ignoreSearch: true});
    const rede = fetch(req).then(r => { if (r && r.ok) c.put(req, r.clone()); return r; }).catch(() => null);
    return hit || (await rede) || c.match("index.html");
  }));
});
