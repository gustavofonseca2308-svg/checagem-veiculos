// ===================================================================
// Checagem de Veículos – módulo de visão (offline, roda no tablet)
// Leitura de placa, tipo do veículo e contagem de eixos.
// Tudo é SUGESTÃO: o agente sempre confirma.
// ===================================================================
(function () {
  const V = {};
  const COCO = { 2: "AUTO", 3: "MOTO", 5: "ONIBUS", 7: "CAMINHAO" };
  const OI = { plate: 568, wheel: 582, tire: 536 };
  const ALF = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
  let ortP = null, sess = {}, CLASSES = null;
  // arquivos grandes publicados em partes (limite de envio); o app junta ao carregar
  const PARTES = {"models/rodas-placa.onnx": 4, "models/placa-ocr.onnx": 2, "ort/ort-wasm-simd-threaded.wasm": 4};
  async function arquivo(caminho) {
    const n = PARTES[caminho];
    if (!n) { const r = await fetch(caminho); if (!r.ok) throw new Error("Arquivo ausente: " + caminho); return new Uint8Array(await r.arrayBuffer()); }
    const bufs = await Promise.all(Array.from({ length: n }, (_, i) => fetch(caminho + ".parte" + (i + 1)).then(r => { if (!r.ok) throw new Error("Arquivo ausente: " + caminho + ".parte" + (i + 1)); return r.arrayBuffer(); })));
    const total = bufs.reduce((s, b) => s + b.byteLength, 0), out = new Uint8Array(total); let o = 0;
    for (const b of bufs) { out.set(new Uint8Array(b), o); o += b.byteLength; }
    return out;
  }

  function carregaScript(src) {
    return new Promise((ok, erro) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = erro; document.head.appendChild(s); });
  }
  async function ortPronto() {
    if (!ortP) ortP = carregaScript("ort/ort.wasm.min.js").then(async () => {
      ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
      ort.env.wasm.wasmBinary = await arquivo("ort/ort-wasm-simd-threaded.wasm"); return ort;
    });
    return ortP;
  }
  async function sessao(nome) {
    await ortPronto();
    if (!sess[nome]) sess[nome] = arquivo("models/" + nome).then(b => ort.InferenceSession.create(b, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
    return sess[nome];
  }
  V.classes = async function () {
    if (!CLASSES) CLASSES = await (await fetch("classes.json")).json();
    return CLASSES;
  };
  // pré-carrega tudo (chamado depois que o app abre)
  V.preparar = async function () {
    await V.classes();
    await Promise.all(["veiculo.onnx", "rodas-placa.onnx", "placa-ocr.onnx"].map(sessao));
    return true;
  };

  // ---------- imagem ----------
  V.abrirImagem = async function (arquivo, max = 1600) {
    const bmp = await createImageBitmap(arquivo, { imageOrientation: "from-image" });
    const k = Math.min(1, max / Math.max(bmp.width, bmp.height));
    const c = document.createElement("canvas"); c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height); bmp.close && bmp.close();
    return c;
  };
  V.jpeg = (canvas, max = 1024, q = 0.72) => new Promise(ok => {
    const k = Math.min(1, max / Math.max(canvas.width, canvas.height));
    const c = document.createElement("canvas"); c.width = Math.round(canvas.width * k); c.height = Math.round(canvas.height * k);
    c.getContext("2d").drawImage(canvas, 0, 0, c.width, c.height); c.toBlob(ok, "image/jpeg", q);
  });

  // ---------- YOLOv8 ----------
  async function yolo(nome, src, rx, ry, rw, rh, nCls, classesQuero, limiar) {
    const S = 640, k = Math.min(S / rw, S / rh), w = Math.round(rw * k), h = Math.round(rh * k), px = (S - w) / 2, py = (S - h) / 2;
    const c = document.createElement("canvas"); c.width = S; c.height = S; const g = c.getContext("2d");
    g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, S, S); g.drawImage(src, rx, ry, rw, rh, px, py, w, h);
    const d = g.getImageData(0, 0, S, S).data, N = S * S, x = new Float32Array(3 * N);
    for (let i = 0; i < N; i++) { x[i] = d[i * 4] / 255; x[i + N] = d[i * 4 + 1] / 255; x[i + 2 * N] = d[i * 4 + 2] / 255; }
    const s = await sessao(nome);
    const out = (await s.run({ images: new ort.Tensor("float32", x, [1, 3, S, S]) })).output0.data;
    const A = 8400, caixas = [];
    for (let a = 0; a < A; a++) {
      for (const cl of classesQuero) {
        const sc = out[(4 + cl) * A + a]; if (sc < limiar) continue;
        const cx = out[a], cy = out[A + a], bw = out[2 * A + a], bh = out[3 * A + a];
        caixas.push({ cl, sc, x1: rx + (cx - bw / 2 - px) / k, y1: ry + (cy - bh / 2 - py) / k, x2: rx + (cx + bw / 2 - px) / k, y2: ry + (cy + bh / 2 - py) / k });
      }
    }
    return nms(caixas, 0.45);
  }
  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const i = ix * iy; return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i);
  }
  function nms(cx, t) {
    cx.sort((a, b) => b.sc - a.sc); const r = [];
    for (const c of cx) if (!r.some(k => iou(k, c) > t)) r.push(c);
    return r;
  }

  // ---------- Placa ----------
  const L2N = { O: "0", Q: "0", D: "0", U: "0", I: "1", L: "1", J: "1", Z: "2", S: "5", B: "8", G: "6", A: "4", T: "7" };
  const N2L = { "0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T", "3": "B", "9": "Q" };
  function corrigeBR(t) {
    t = t.replace(/[^A-Z0-9]/g, "");
    if (t.length > 7) t = t.slice(0, 7);
    if (t.length !== 7) return t;
    const a = t.split("");
    for (const i of [0, 1, 2]) if (/\d/.test(a[i])) a[i] = N2L[a[i]] || a[i];
    for (const i of [3, 5, 6]) if (/[A-Z]/.test(a[i])) a[i] = L2N[a[i]] || a[i];
    return a.join("");
  }
  async function ocr(src, x, y, w, h) {
    const c = document.createElement("canvas"); c.width = 128; c.height = 64; const g = c.getContext("2d");
    g.imageSmoothingQuality = "high"; g.drawImage(src, x, y, w, h, 0, 0, 128, 64);
    const d = g.getImageData(0, 0, 128, 64).data, u = new Uint8Array(128 * 64 * 3);
    for (let i = 0, j = 0; i < d.length; i += 4) { u[j++] = d[i]; u[j++] = d[i + 1]; u[j++] = d[i + 2]; }
    const s = await sessao("placa-ocr.onnx");
    const p = (await s.run({ input: new ort.Tensor("uint8", u, [1, 64, 128, 3]) })).plate.data;
    let txt = "", conf = 0, n = 0;
    for (let k = 0; k < 10; k++) {
      let bi = 0, bv = -1; for (let c2 = 0; c2 < 37; c2++) { const v = p[k * 37 + c2]; if (v > bv) { bv = v; bi = c2; } }
      if (ALF[bi] === "_") continue; txt += ALF[bi]; conf += bv; n++;
    }
    return { texto: txt, conf: n ? conf / n : 0 };
  }
  V.lerPlaca = async function (canvas) {
    const W = canvas.width, H = canvas.height;
    const cx = await yolo("rodas-placa.onnx", canvas, 0, 0, W, H, 601, [OI.plate], 0.15);
    const tentativas = [];
    for (const b of cx.slice(0, 3)) {
      const mx = (b.x2 - b.x1) * 0.06, my = (b.y2 - b.y1) * 0.12;
      const x = Math.max(0, b.x1 - mx), y = Math.max(0, b.y1 - my), w = Math.min(W - x, b.x2 - b.x1 + 2 * mx), h = Math.min(H - y, b.y2 - b.y1 + 2 * my);
      const r = await ocr(canvas, x, y, w, h); r.caixa = { x, y, w, h }; tentativas.push(r);
    }
    if (!tentativas.some(t => t.conf > 0.6)) { // placa ocupando boa parte da foto: tenta recortes centrais
      for (const f of [0.95, 0.8, 0.65, 0.5]) for (const asp of [3.1, 2.4]) {
        const w = Math.min(W * f, H * 0.95 * asp), h = w / asp;
        const r = await ocr(canvas, (W - w) / 2, (H - h) / 2, w, h); r.caixa = { x: (W - w) / 2, y: (H - h) / 2, w, h }; tentativas.push(r);
      }
    }
    tentativas.forEach(t => { t.placa = corrigeBR(t.texto); t.valida = /^[A-Z]{3}\d[A-Z0-9]\d{2}$/.test(t.placa); });
    tentativas.sort((a, b) => (b.valida - a.valida) || (b.conf - a.conf));
    return tentativas[0];
  };

  // ---------- Veículo e eixos ----------
  V.analisarVeiculo = async function (canvas) {
    const W = canvas.width, H = canvas.height;
    const vs = await yolo("veiculo.onnx", canvas, 0, 0, W, H, 80, [2, 3, 5, 7], 0.25);
    if (!vs.length) return { tipo: null, rodas: [], eixos: 0, grupos: [] };
    // veículo principal: maior área (o que o agente enquadrou)
    vs.sort((a, b) => (b.x2 - b.x1) * (b.y2 - b.y1) - (a.x2 - a.x1) * (a.y2 - a.y1));
    const v = vs[0], tipo = COCO[v.cl];
    const r = { tipo, conf: v.sc, caixa: v, rodas: [], eixos: 0, grupos: [] };
    if (tipo !== "CAMINHAO" && tipo !== "ONIBUS") return r;
    // faixa inferior do veículo, onde estão as rodas
    const vx = Math.max(0, v.x1 - (v.x2 - v.x1) * 0.03), vw = Math.min(W - vx, (v.x2 - v.x1) * 1.06);
    const vh = v.y2 - v.y1, sy = Math.max(0, v.y1 + vh * 0.35), sh = Math.min(H - sy, vh * 0.75);
    const blocos = Math.max(1, Math.ceil(vw / sh / 4.5)), passo = vw / blocos, larg = Math.min(vw, passo * 1.25);
    let rodas = [];
    for (let i = 0; i < blocos; i++) {
      const bx = Math.min(vx + i * passo, vx + vw - larg);
      rodas = rodas.concat(await yolo("rodas-placa.onnx", canvas, bx, sy, larg, sh, 601, [OI.wheel, OI.tire], 0.18));
    }
    rodas = nms(rodas, 0.3);
    if (rodas.length) {
      const hs = rodas.map(b => b.y2 - b.y1).sort((a, b) => a - b), med = hs[Math.floor(hs.length / 2)];
      rodas = rodas.filter(b => (b.y2 - b.y1) > med * 0.5 && (b.y2 - b.y1) < med * 1.8 && (b.y1 + b.y2) / 2 > v.y1 + vh * 0.45);
      // uma roda por posição de eixo (lado visível)
      rodas.sort((a, b) => (a.x1 + a.x2) - (b.x1 + b.x2));
      const eix = [];
      for (const b of rodas) {
        const c = (b.x1 + b.x2) / 2, l = eix[eix.length - 1];
        if (l && c - (l.x1 + l.x2) / 2 < (b.x2 - b.x1) * 0.55) { if (b.sc > l.sc) eix[eix.length - 1] = b; } else eix.push(b);
      }
      rodas = eix;
      const diam = med;
      const grupos = []; let g = 1;
      for (let i = 1; i < rodas.length; i++) {
        const gap = (rodas[i].x1 + rodas[i].x2) / 2 - (rodas[i - 1].x1 + rodas[i - 1].x2) / 2;
        if (gap < diam * 1.75) g++; else { grupos.push(g); g = 1; }
      }
      grupos.push(g);
      r.rodas = rodas; r.eixos = rodas.length; r.grupos = grupos;
    }
    return r;
  };

  // ---------- Classes da Portaria 268/2022 ----------
  function dist(a, b) { // distância de edição entre sequências de grupos
    const m = a.length, n = b.length, d = [];
    for (let i = 0; i <= m; i++) { d[i] = [i]; for (let j = 1; j <= n; j++) d[i][j] = i ? 0 : j; }
    for (let i = 1; i <= m; i++) for (let j = 1; j <= n; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    return d[m][n];
  }
  V.familiasDoTipo = t => t === "ONIBUS" ? /^O/ : /^C/;
  V.candidatas = async function (tipo, eixos, grupos, n = 8) {
    const C = await V.classes(), fam = V.familiasDoTipo(tipo === "ONIBUS" ? "ONIBUS" : "CAMINHAO");
    const lista = C.filter(c => fam.test(c.c)).map(c => {
      let s = Math.abs(c.e - eixos) * 3;
      if (grupos && grupos.length) s += Math.min(dist(c.g, grupos), dist(c.g, [...grupos].reverse())) * 0.8;
      if (c.aet) s += 0.6; // composições comuns primeiro
      return { ...c, s };
    });
    lista.sort((a, b) => a.s - b.s || a.e - b.e);
    return lista.slice(0, n);
  };
  V.tipoDaClasse = c => {
    if (/^O/.test(c.c)) return "ONIBUS";
    const f = c.c.replace(/\d+\+?$/, "");
    if (f === "C") return c.e <= 2 ? "CAM2" : "CAM3";
    if (f === "CTS" || f === "CR") return c.e <= 6 ? "CARRETA" : "BITREM";
    return "BITREM";
  };

  // ---------- Fotos (IndexedDB) ----------
  let dbP = null;
  function db() {
    if (!dbP) dbP = new Promise((ok, erro) => { const r = indexedDB.open("checagem-fotos", 1); r.onupgradeneeded = () => r.result.createObjectStore("fotos", { keyPath: "id" }); r.onsuccess = () => ok(r.result); r.onerror = () => erro(r.error); });
    return dbP;
  }
  V.salvarFoto = async (id, blob, extra = {}) => { const d = await db(); return new Promise(ok => { const t = d.transaction("fotos", "readwrite"); t.objectStore("fotos").put({ id, blob, ts: Date.now(), ...extra }); t.oncomplete = ok; }); };
  V.lerFoto = async id => { const d = await db(); return new Promise(ok => { const r = d.transaction("fotos").objectStore("fotos").get(id); r.onsuccess = () => ok(r.result && r.result.blob); r.onerror = () => ok(null); }); };
  V.limparFotos = async dias => {
    const d = await db(), lim = Date.now() - dias * 864e5; let n = 0;
    return new Promise(ok => { const t = d.transaction("fotos", "readwrite"); t.objectStore("fotos").openCursor().onsuccess = e => { const c = e.target.result; if (!c) return; if (c.value.ts < lim) { c.delete(); n++; } c.continue(); }; t.oncomplete = () => ok(n); });
  };
  V.contarFotos = async () => { const d = await db(); return new Promise(ok => { const r = d.transaction("fotos").objectStore("fotos").count(); r.onsuccess = () => ok(r.result); }); };

  window.Visao = V;
})();
