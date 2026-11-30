// Checagem de Veículos – funciona offline. Altere VERSAO a cada publicação.
const VERSAO = "cv-2026-11-30g";
const ARQUIVOS = ["./", "index.html", "demo.html", "manifest.webmanifest", "icon-192.png", "icon-512.png",
  "visao.js", "classes.json", "veiculo.onnx", "rodas-placa.onnx.parte1", "rodas-placa.onnx.parte2", "rodas-placa.onnx.parte3", "rodas-placa.onnx.parte4", "placa-ocr.onnx.parte1", "placa-ocr.onnx.parte2", "ort-wasm-simd-threaded.wasm.parte1", "ort-wasm-simd-threaded.wasm.parte2", "ort-wasm-simd-threaded.wasm.parte3", "ort-wasm-simd-threaded.wasm.parte4", "ort.wasm.min.js", "ort-wasm-simd-threaded.mjs"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSAO).then(c => c.addAll(ARQUIVOS.map(u => new Request(u, { cache: "reload" })))).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSAO).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== location.origin) return;
  // Páginas: tenta a versão mais nova (internet) e, sem sinal, abre a guardada no aparelho.
  if (req.mode === "navigate") {
    e.respondWith(caches.open(VERSAO).then(async c => {
      const chave = new URL(req.url).pathname.endsWith("demo.html") ? "demo.html" : "index.html";
      try {
        const r = await Promise.race([fetch(req.url, { cache: "no-cache" }), new Promise((_, x) => setTimeout(() => x(), 4000))]);
        if (r && r.ok) { c.put(chave, r.clone()); return r; }
      } catch (_) {}
      return (await c.match(chave)) || fetch(req);
    }));
    return;
  }
  // Demais arquivos (modelos, scripts): do aparelho, atualizando em segundo plano.
  e.respondWith(caches.open(VERSAO).then(async c => {
    const hit = await c.match(req, { ignoreSearch: true });
    const rede = fetch(req, { cache: "no-cache" }).then(r => { if (r && r.ok) c.put(req, r.clone()); return r; }).catch(() => null);
    return hit || (await rede) || c.match("index.html");
  }));
});
