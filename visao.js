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
  const PARTES = {"rodas-placa.onnx": 4, "placa-ocr.onnx": 2, "ort-wasm-simd-threaded.wasm": 4};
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
    if (!ortP) ortP = carregaScript("ort.wasm.min.js").then(async () => {
      ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("./", location.href).href;
      ort.env.wasm.wasmBinary = await arquivo("ort-wasm-simd-threaded.wasm"); return ort;
    });
    return ortP;
  }
  async function sessao(nome) {
    await ortPronto();
    if (!sess[nome]) sess[nome] = arquivo(nome).then(b => ort.InferenceSession.create(b, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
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
  // leitura com limite de tempo: nunca deixa o agente esperando (opc.cancelado() interrompe)
  V.lerPlaca = async function (canvas, opc = {}) {
    const W = canvas.width, H = canvas.height, t0 = performance.now();
    const orc = opc.orcamento || 6000, parar = () => (opc.cancelado && opc.cancelado()) || performance.now() - t0 > orc;
    const folga = () => new Promise(r => setTimeout(r, 0));
    const tentativas = [];
    const ok = t => /^[A-Z]{3}\d[A-Z0-9]\d{2}$/.test(corrigeBR(t.texto)) && t.conf > 0.8;
    async function lerCaixas(cx) {
      for (const b of cx.slice(0, 3)) {
        const mx = (b.x2 - b.x1) * 0.06, my = (b.y2 - b.y1) * 0.12;
        const x = Math.max(0, b.x1 - mx), y = Math.max(0, b.y1 - my), w = Math.min(W - x, b.x2 - b.x1 + 2 * mx), h = Math.min(H - y, b.y2 - b.y1 + 2 * my);
        const r = await ocr(canvas, x, y, w, h); r.caixa = { x, y, w, h }; tentativas.push(r);
      }
    }
    await lerCaixas(await yolo("rodas-placa.onnx", canvas, 0, 0, W, H, 601, [OI.plate], 0.15));
    if (!tentativas.some(ok) && !parar()) { // placa pequena na foto: procura de novo no centro ampliado
      await folga();
      const cw = W * 0.6, ch = H * 0.6;
      await lerCaixas(await yolo("rodas-placa.onnx", canvas, (W - cw) / 2, (H - ch) / 2, cw, ch, 601, [OI.plate], 0.15));
    }
    if (!tentativas.some(ok) && !parar()) { // ainda não achou: varre recortes no formato de placa, do centro para as bordas, até o limite de tempo
      const rec = [];
      for (const f of [0.9, 0.7, 0.55, 0.42]) for (const asp of [3.1, 2.5]) {
        const w = Math.min(W * f, H * 0.95 * asp), h = w / asp;
        const sx = Math.max(1, Math.round((W - w) / (w * 0.35))), sy = Math.max(1, Math.round((H - h) / (h * 0.6)));
        for (let i = 0; i <= sx; i++) for (let j = 0; j <= sy; j++) {
          const x = (W - w) * i / sx, y = (H - h) * j / sy;
          rec.push({ x, y, w, h, d: Math.hypot(x + w / 2 - W / 2, y + h / 2 - H / 2) / Math.max(W, H) + (0.9 - f) * 0.15 });
        }
      }
      rec.sort((a, b) => a.d - b.d);
      for (let n = 0; n < rec.length && !parar(); n++) {
        const c = rec[n], r = await ocr(canvas, c.x, c.y, c.w, c.h); r.caixa = { x: c.x, y: c.y, w: c.w, h: c.h }; tentativas.push(r);
        if (ok(r) && r.conf > 0.97) break;
        if (n % 4 === 3) await folga();
      }
    }
    if (!tentativas.length) return { placa: "", texto: "", conf: 0, valida: false };
    tentativas.forEach(t => { t.placa = corrigeBR(t.texto); t.valida = /^[A-Z]{3}\d[A-Z0-9]\d{2}$/.test(t.placa); });
    tentativas.sort((a, b) => (b.valida - a.valida) || (b.conf - a.conf));
    return tentativas[0];
  };

  // ---------- Veículo e eixos ----------
  V.analisarVeiculo = async function (canvas) {
    const W = canvas.width, H = canvas.height;
    const vs = await yolo("veiculo.onnx", canvas, 0, 0, W, H, 80, [2, 3, 5, 7], 0.25);
    if (!vs.length) return { tipo: null, rodas: [], eixos: 0, grupos: [] };
    const area = v => (v.x2 - v.x1) * (v.y2 - v.y1), cx = b => (b.x1 + b.x2) / 2;
    vs.sort((a, b) => area(b) - area(a));
    const v = vs[0]; let tipo = COCO[v.cl];
    const r = { tipo, conf: v.sc, caixa: v, rodas: [], eixos: 0, grupos: [] };
    // segunda opinião (Open Images): carro × caminhão × van, e rodas na imagem inteira
    const oi = await yolo("rodas-placa.onnx", canvas, 0, 0, W, H, 601, [OI.wheel, OI.tire, 90, 558, 564, 73], 0.12);
    if (tipo === "CAMINHAO") {
      const viz = oi.filter(o => [90, 558, 564].includes(o.cl) && iou(o, v) > 0.5);
      const sc = c => Math.max(0, ...viz.filter(o => o.cl === c).map(o => o.sc));
      if (sc(90) > sc(558) && sc(90) > 0.3) { r.tipo = "CAMINHONETE"; return r; } // picape/caminhonete
    }
    if (r.tipo !== "CAMINHAO" && r.tipo !== "ONIBUS") return r;
    // veículo principal: junta caixas vizinhas da mesma composição (reboques)
    const tr = vs.filter(x => x.cl === 5 || x.cl === 7);
    let m = { x1: v.x1, y1: v.y1, x2: v.x2, y2: v.y2 }; const outros = [];
    // extensão do veículo confirmada pelo segundo modelo (caminhão/ônibus do Open Images sobre a mesma caixa)
    for (const o of oi.filter(o => (o.cl === 558 || o.cl === 73) && o.sc > 0.25)) {
      const ix = Math.min(o.x2, m.x2) - Math.max(o.x1, m.x1), iy = Math.min(o.y2, m.y2) - Math.max(o.y1, m.y1);
      if (ix > 0 && iy > 0 && ix * iy > 0.5 * Math.min(area(o), area(m))) m = { x1: Math.min(m.x1, o.x1), y1: Math.min(m.y1, o.y1), x2: Math.max(m.x2, o.x2), y2: Math.max(m.y2, o.y2) };
    }
    for (const o of tr.slice(1)) {
      const ov = Math.min(o.x2, m.x2) - Math.max(o.x1, m.x1);
      if (o.x1 < m.x2 + 0.03 * W && o.x2 > m.x1 - 0.03 * W && Math.abs(o.y2 - m.y2) < 0.32 * (m.y2 - m.y1) && ov < 0.15 * Math.min(o.x2 - o.x1, m.x2 - m.x1))
        m = { x1: Math.min(m.x1, o.x1), y1: Math.min(m.y1, o.y1), x2: Math.max(m.x2, o.x2), y2: Math.max(m.y2, o.y2) };
      else outros.push(o);
    }
    // rodas: imagem inteira + recortes ampliados na faixa das rodas (pega rodas pequenas/distantes)
    let rodas = oi.filter(o => o.cl === OI.wheel || o.cl === OI.tire);
    const y0 = v.y1 + (v.y2 - v.y1) * 0.35, y1 = Math.min(H, v.y2 + (v.y2 - v.y1) * 0.08), bh = y1 - y0;
    const x0 = Math.max(0, m.x1 - 0.05 * W), x1 = Math.min(W, m.x2 + 0.05 * W);
    const tw = Math.min(x1 - x0, Math.max(bh * 1.8, W * 0.22)), n = Math.max(1, Math.ceil((x1 - x0 - tw) / (tw * 0.65)) + 1);
    for (let i = 0; i < n; i++) {
      const bx = x0 + (x1 - x0 - tw) * (n > 1 ? i / (n - 1) : 0);
      rodas = rodas.concat(await yolo("rodas-placa.onnx", canvas, bx, y0, tw, bh, 601, [OI.wheel, OI.tire], 0.12));
    }
    rodas = nms(rodas, 0.3);
    const dentro = b => cx(b) > m.x1 - 0.03 * W && cx(b) < m.x2 + 0.03 * W;
    let P = rodas.filter(b => dentro(b) && (b.y1 + b.y2) / 2 > m.y1 + (m.y2 - m.y1) * 0.3 &&
      !outros.some(o => o.x1 < cx(b) && cx(b) < o.x2 && !(m.x1 < cx(b) && cx(b) < m.x2)))
      .map(b => ({ x: cx(b), y: b.y2, h: b.y2 - b.y1, b }));
    if (!P.length) return r;
    // linha do chão (rodas do lado visível do mesmo veículo)
    let melhor = null;
    for (let i = 0; i < P.length; i++) for (let j = i; j < P.length; j++) {
      let sl = 0, ic = P[i].y;
      if (i !== j) { if (Math.abs(P[j].x - P[i].x) < 1) continue; sl = (P[j].y - P[i].y) / (P[j].x - P[i].x); ic = P[i].y - sl * P[i].x; }
      if (Math.abs(sl) > 1.2) continue;
      const inl = P.filter(p => Math.abs(p.y - (sl * p.x + ic)) < 0.35 * p.h), sc = inl.reduce((s, p) => s + p.b.sc, 0);
      if (!melhor || sc > melhor.sc) melhor = { sc, inl };
    }
    let inl = melhor ? melhor.inl : P;
    // perspectiva: o tamanho da roda muda aos poucos ao longo do veículo; remove o que destoa
    while (inl.length >= 3) {
      const nn = inl.length, mx = inl.reduce((s, p) => s + p.x, 0) / nn, mh = inl.reduce((s, p) => s + p.h, 0) / nn;
      let sxx = 0, sxy = 0; inl.forEach(p => { sxx += (p.x - mx) ** 2; sxy += (p.x - mx) * (p.h - mh); });
      const bb = sxx ? sxy / sxx : 0, res = inl.map(p => Math.abs(Math.log(p.h / Math.max(1, mh + bb * (p.x - mx)))));
      const k = res.indexOf(Math.max(...res)); if (res[k] > Math.log(1.6)) inl.splice(k, 1); else break;
    }
    inl.sort((a, b) => a.x - b.x);
    const ded = [];
    for (const p of inl) {
      const l = ded[ded.length - 1];
      if (l && Math.min(p.b.x2, l.b.x2) - Math.max(p.b.x1, l.b.x1) > 0.3 * Math.min(p.b.x2 - p.b.x1, l.b.x2 - l.b.x1)) { if (p.b.sc > l.b.sc) ded[ded.length - 1] = p; }
      else ded.push(p);
    }
    const grupos = []; let g = 1;
    for (let i = 1; i < ded.length; i++) { if (ded[i].x - ded[i - 1].x < 1.6 * (ded[i].h + ded[i - 1].h) / 2) g++; else { grupos.push(g); g = 1; } }
    grupos.push(g);
    r.rodas = ded.map(p => p.b); r.eixos = ded.length; r.grupos = grupos;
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
      let s = c.e > eixos ? (c.e - eixos) * 1.5 : (eixos - c.e) * 3;
      if (grupos && grupos.length > 1) s += Math.min(dist(c.g, grupos), dist(c.g, [...grupos].reverse())) * 0.8;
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
