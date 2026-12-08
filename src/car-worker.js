// Runs the AI off the main thread so the camera and the HUD stay smooth.
// Per photo:
//   1. find every vehicle (DETR boxes) and trace its outline (SlimSAM)
//   2. ask CLIP which car on our list it looks most like, which years, what shape it is in,
//      what body style it is, and whether it is a real car at all (not a cartoon or a toy)
// Models are fetched the first time and cached by the browser. Everything runs on
// WebAssembly (CPU): slower than a GPU, but it behaves the same everywhere.
//
// Memory: only ONE model is ever alive at a time: load it from the browser cache, use it, free
// it. A phone browser kills a tab that uses too much, and even on a laptop, keeping them all
// loaded made scans ~4x slower (33 s vs 7.4 s measured) from memory pressure.
import {
  env, pipeline, AutoModel, AutoTokenizer, AutoProcessor, SamModel,
  CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage, Tensor,
} from '@huggingface/transformers';
import { CARS, CONDITIONS, BODIES, REALITY, GATE, erasFor, textTargets } from './catalog.js';

const DET_MODEL = 'Xenova/detr-resnet-50'; // Apache-2.0, ~45 MB quantized
const SAM_MODEL = 'Xenova/slimsam-77-uniform'; // Apache-2.0, ~10 MB quantized
const CLIP_MODEL = 'Xenova/clip-vit-base-patch32'; // MIT, ~150 MB quantized (text + vision)
// Optional: a YOLO-seg ONNX exported by notebooks/train_car_scanner.ipynb.
// If public/models/car-seg/config.json exists, it replaces DETR + SAM.
const LOCAL_SEG = 'car-seg';
const VEHICLES = new Set(['car', 'truck']); // COCO calls pickups "truck"
let maxCars = 8; // the page lowers this on phones
let lite = false; // after a crash: skip the outline tracer and use plain boxes
let lowMem = true; // one model in memory at a time (see top of file)
let phone = false; // phones also get a smaller detector input

env.allowLocalModels = false;
// On the deployed site, models come through our own /hf/ pass-through (see worker/index.js),
// because Hugging Face blocks browser downloads from *.workers.dev. Local dev goes direct.
if (!/^(localhost|127\.0\.0\.1)$/.test(self.location.hostname)) env.remoteHost = self.location.origin + '/hf/';

let seg = null; // { kind: 'detr' | 'yolo', ... }
let carEmb = null, condEmb = null, bodyEmb = null, realEmb = null, gateEmb = null;
const eraEmb = new Map();

const post = (m, t) => self.postMessage(m, t || []);
const progress = (p) => {
  if (p.status === 'progress' && p.total) post({ type: 'progress', file: `${p.name}/${p.file}`, loaded: p.loaded, total: p.total });
};

// Step timings for the console ("under the hood"), so slow steps are easy to spot.
const T = [];
const tick = (label, t) => T.push(label + ' ' + Math.round(performance.now() - t) + 'ms');

// ---------- model manager ----------
const Q8 = { device: 'wasm', dtype: 'q8', progress_callback: progress };
const LOADERS = {
  det: async () => {
    const det = await pipeline('object-detection', DET_MODEL, Q8);
    // DETR's default is to enlarge every photo to ~1333x800 before looking. Cars are big
    // objects, so 800x480 finds the same ones: measured 1.1 s instead of 18 s on a laptop,
    // same cars at the same confidence. Phones go a little smaller still. Less memory too.
    det.processor.image_processor.size = phone ? { shortest_edge: 400, longest_edge: 666 } : { shortest_edge: 480, longest_edge: 800 };
    return det;
  },
  sam: () => SamModel.from_pretrained(SAM_MODEL, Q8),
  samProc: () => AutoProcessor.from_pretrained(SAM_MODEL, { progress_callback: progress }),
  clipProc: () => AutoProcessor.from_pretrained(CLIP_MODEL, { progress_callback: progress }),
  vision: () => CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL, Q8),
};
const HEAVY = new Set(['det', 'sam', 'vision']); // the ones worth freeing on a phone
const live = {};
async function use(name) {
  if (!live[name]) live[name] = await LOADERS[name]();
  return live[name];
}
async function done(name) {
  if (!lowMem || !HEAVY.has(name) || !live[name]) return;
  const m = live[name];
  delete live[name];
  try { await m.dispose?.(); } catch { /* already gone */ }
}

// ---------- loading ----------
async function findLocalSeg() {
  try {
    const r = await fetch(`/models/${LOCAL_SEG}/config.json`, { cache: 'no-cache' });
    if (!r.ok || !/json/.test(r.headers.get('content-type') || '')) return null;
    const cfg = await r.json();
    return cfg?.id2label ? cfg : null;
  } catch {
    return null;
  }
}

async function loadYolo(cfg) {
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  try {
    const model = await AutoModel.from_pretrained(LOCAL_SEG, { device: 'wasm', dtype: 'fp32', progress_callback: progress });
    const ids = Object.entries(cfg.id2label).filter(([, n]) => VEHICLES.has(n)).map(([i]) => +i);
    if (!ids.length) throw new Error('the local model has no car or truck class');
    seg = { kind: 'yolo', model, ids, names: cfg.id2label, size: cfg.imgsz || 640 };
  } finally {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
  }
}

async function embedText(tokenizer, textModel, texts, onBatch) {
  const out = [];
  for (let i = 0; i < texts.length; i += 16) {
    const inputs = tokenizer(texts.slice(i, i + 16), { padding: true, truncation: true });
    const { text_embeds } = await textModel(inputs);
    const d = text_embeds.dims[1];
    for (let r = 0; r < text_embeds.dims[0]; r++) out.push(unit(text_embeds.data.slice(r * d, (r + 1) * d)));
    text_embeds.dispose?.();
    onBatch?.(Math.min(i + 16, texts.length), texts.length);
  }
  return out;
}

// The sentences CLIP compares photos against never change, so their vectors are worked out
// ahead of time. In order of preference:
//   1. /clip-text.bin, computed at build time by scripts/embed-text.mjs (instant, no 67 MB model)
//   2. the browser cache, from an earlier visit
//   3. work them out here (slow on a phone, a minute or more), then cache them
const D = 512;
const EMB_KEY = '/car-scan-text-embeddings-v3-' + CARS.length;
async function textEmbeddings() {
  const targets = textTargets();
  const want = targets.length * D;
  let flat = null;
  try {
    const r = await fetch('/clip-text.bin');
    if (r.ok && /octet-stream|binary/.test(r.headers.get('content-type') || 'application/octet-stream')) {
      const f = new Float32Array(await r.arrayBuffer());
      if (f.length === want) flat = f;
    }
  } catch { /* not there (local dev without the build step) */ }
  if (!flat) {
    try {
      const hit = await (await caches.open('car-scan')).match(EMB_KEY);
      if (hit) {
        const f = new Float32Array(await hit.arrayBuffer());
        if (f.length === want) flat = f;
      }
    } catch { /* no Cache Storage (private mode) */ }
  }
  if (!flat) {
    post({ type: 'stage', text: `Teaching it ${CARS.length} cars (first time only)…` });
    const tokenizer = await AutoTokenizer.from_pretrained(CLIP_MODEL, { progress_callback: progress });
    const textModel = await CLIPTextModelWithProjection.from_pretrained(CLIP_MODEL, Q8);
    const sentences = targets.flat();
    const embs = await embedText(tokenizer, textModel, sentences, (done, all) =>
      post({ type: 'stage', text: `Teaching it ${CARS.length} cars (first time only)… ${Math.round((done / all) * 100)}%` }));
    try { await textModel.dispose?.(); } catch { /* fine */ }
    flat = new Float32Array(want);
    let k = 0;
    targets.forEach((t, i) => {
      const avg = new Float32Array(D);
      for (let j = 0; j < t.length; j++, k++) for (let d = 0; d < D; d++) avg[d] += embs[k][d];
      flat.set(unit(avg), i * D);
    });
    try { await (await caches.open('car-scan')).put(EMB_KEY, new Response(flat.buffer.slice(0))); } catch { /* fine */ }
  }
  const row = (i) => flat.subarray(i * D, (i + 1) * D);
  let k = 0;
  carEmb = CARS.map(() => row(k++));
  condEmb = CONDITIONS.map(() => row(k++));
  CARS.forEach((c, i) => eraEmb.set(i, erasFor(c).map(() => row(k++))));
  bodyEmb = BODIES.map(() => row(k++));
  realEmb = REALITY.map(() => row(k++));
  gateEmb = GATE.map(() => row(k++));
}

async function load(opts = {}) {
  try {
    lite = !!opts.lite;
    lowMem = opts.lowMem !== false || lite;
    phone = !!opts.phone;
    if (opts.maxCars) maxCars = opts.maxCars;
    if (lowMem) env.backends.onnx.wasm.numThreads = 1;
    // Text first, then throw that model away, so it never sits in memory next to the others.
    await textEmbeddings();
    const cfg = await findLocalSeg();
    if (cfg) {
      post({ type: 'stage', text: 'Loading your YOLO car finder…' });
      try { await loadYolo(cfg); } catch (err) { post({ type: 'note', text: 'Local YOLO model failed, using DETR: ' + String(err?.message || err) }); }
    }
    if (!seg) seg = { kind: 'detr' };
    // Download (or open from cache) each model once now, so the first scan does not wait and a
    // broken download shows up here rather than mid-scan. On phones each is freed right away.
    const steps = [
      ...(seg.kind === 'detr' ? [['det', 'Loading the car finder…']] : []),
      ...(seg.kind === 'detr' && !lite ? [['sam', 'Loading the outline tracer…'], ['samProc', '']] : []),
      ['clipProc', ''],
      ['vision', 'Loading the car expert (CLIP)…'],
    ];
    for (const [name, text] of steps) {
      if (text) post({ type: 'stage', text });
      await use(name);
      await done(name);
    }
    post({ type: 'ready', segmenter: seg.kind, lite, lowMem });
  } catch (err) {
    post({ type: 'error', message: String(err?.message || err) });
  }
}

// ---------- small maths ----------
function unit(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  const o = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) o[i] = v[i] / s;
  return o;
}
// CLIP's way of turning "how alike are these" into percentages (its logit scale is 100).
function softmaxSim(img, embs) {
  const z = embs.map((e) => {
    let d = 0;
    for (let i = 0; i < e.length; i++) d += e[i] * img[i];
    return d * 100;
  });
  const mx = Math.max(...z);
  const ex = z.map((v) => Math.exp(v - mx));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / sum);
}
function boxOf(mask, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) {
        area++;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  return { box: [x0, y0, x1, y1], area };
}

// ---------- step 1a: DETR boxes + SlimSAM outlines (the default) ----------
function iouBox(a, b) {
  const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

async function segmentDetr(image) {
  const { width: w, height: h } = image;
  let t = performance.now();
  const det = await use('det');
  tick('load detector', t); t = performance.now();
  // One pass at a low bar; use the confident (>= 0.5) boxes, and only if there are none,
  // fall back to the shakier ones (0.3-0.5): unusual angles, renders, dark photos.
  const all = (await det(image, { threshold: 0.3, percentage: false })).filter((d) => VEHICLES.has(d.label));
  await done('det');
  tick('detect', t);
  const sure = all.filter((d) => d.score >= 0.5);
  const raw = sure.length ? sure : all;
  // DETR often reports one vehicle as both "car" and "truck": keep the most confident box.
  const boxes = [];
  let tiny = 0; // vehicles found but too small (far away) to say anything useful about
  for (const d of raw.sort((a, b) => b.score - a.score)) {
    const b = [
      Math.max(0, Math.round(d.box.xmin)), Math.max(0, Math.round(d.box.ymin)),
      Math.min(w - 1, Math.round(d.box.xmax)), Math.min(h - 1, Math.round(d.box.ymax)),
    ];
    if ((b[2] - b[0]) * (b[3] - b[1]) < w * h * 0.012) { tiny++; continue; }
    if (boxes.some((k) => iouBox(k.b, b) > 0.6)) continue;
    boxes.push({ b, label: d.label, score: d.score });
    if (boxes.length === maxCars) break;
  }
  if (!boxes.length) return { found: [], tiny };
  const boxMask = (k) => {
    const mask = new Uint8Array(w * h);
    for (let y = k.b[1]; y <= k.b[3]; y++) mask.fill(255, y * w + k.b[0], y * w + k.b[2] + 1);
    return { label: k.label, score: k.score, mask, ...boxOf(mask, w, h) };
  };
  if (lite) return { found: boxes.map(boxMask), tiny };
  try {
    return { found: await traceOutlines(image, boxes, boxMask), tiny };
  } catch (err) {
    // The outline is a nice-to-have: if SAM fails (often memory on a phone), keep the boxes.
    await done('sam');
    post({ type: 'note', text: 'Outline tracer failed, using boxes: ' + String(err?.message || err) });
    return { found: boxes.map(boxMask), tiny };
  }
}

async function traceOutlines(image, boxes, boxMask) {
  const { width: w, height: h } = image;
  let t = performance.now();
  const sam = await use('sam'), samProc = await use('samProc');
  tick('load outliner', t); t = performance.now();

  // One SAM pass for the whole photo. This ONNX build of SlimSAM ignores box prompts, so each car
  // is described by 5 points in a cross over the middle of its box. (A single centre point made
  // SAM pick out just a door: on a real test it outlined 2% of the car; 5 points got ~70% of the
  // box, the whole car, at 0.99 confidence.)
  const cross = (b) => {
    const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, bw = b[2] - b[0], bh = b[3] - b[1];
    return [[cx - bw * 0.25, cy], [cx, cy], [cx + bw * 0.25, cy], [cx, cy - bh * 0.2], [cx, cy + bh * 0.2]];
  };
  const inputs = await samProc(image, {
    input_points: [boxes.map((k) => cross(k.b))],
    input_labels: [boxes.map(() => [1, 1, 1, 1, 1])],
  });
  const emb = await sam.get_image_embeddings(inputs);
  tick('outline encode', t); t = performance.now();
  const out = await sam({ ...emb, input_points: inputs.input_points, input_labels: inputs.input_labels });
  // SAM offers 3 outlines per car. Keep only the one it rates best *before* scaling up to photo
  // size: scaling all of them made several full-size float masks per car, too much for a phone.
  const [, B, K, mh, mw] = out.pred_masks.dims;
  const iou = out.iou_scores.data, low = out.pred_masks.data;
  const pick = new Float32Array(B * mh * mw);
  for (let i = 0; i < B; i++) {
    let best = 0;
    for (let j = 1; j < K; j++) if (iou[i * K + j] > iou[i * K + best]) best = j;
    pick.set(low.subarray((i * K + best) * mh * mw, (i * K + best + 1) * mh * mw), i * mh * mw);
  }
  const masks = (await samProc.post_process_masks(new Tensor('float32', pick, [1, B, 1, mh, mw]), inputs.original_sizes, inputs.reshaped_input_sizes))[0];
  const n = w * h, src = masks.data;

  const found = [];
  boxes.forEach((k, i) => {
    // Keep the outline inside a slightly padded box, so it can't spill onto the car next door.
    const px = (k.b[2] - k.b[0]) * 0.03, py = (k.b[3] - k.b[1]) * 0.03;
    const x0 = Math.max(0, k.b[0] - px), y0 = Math.max(0, k.b[1] - py), x1 = Math.min(w - 1, k.b[2] + px), y1 = Math.min(h - 1, k.b[3] + py);
    const off = i * n;
    const mask = new Uint8Array(n);
    for (let y = Math.floor(y0); y <= y1; y++) for (let x = Math.floor(x0); x <= x1; x++) if (src[off + y * w + x]) mask[y * w + x] = 255;
    const bb = boxOf(mask, w, h);
    // If SAM came back nearly empty, fall back to the box itself so the car still gets locked.
    found.push(bb.area < (k.b[2] - k.b[0]) * (k.b[3] - k.b[1]) * 0.2 ? boxMask(k) : { label: k.label, score: k.score, mask, ...bb });
  });
  emb.image_embeddings?.dispose?.();
  emb.image_positional_embeddings?.dispose?.();
  await done('sam');
  tick('outline masks', t);
  return found;
}

// ---------- step 1b: YOLO-seg (your own export from the notebook) ----------
// Standard Ultralytics ONNX layout: output0 = [1, 4 + classes + 32, N] boxes, class scores
// and 32 mask weights per candidate; output1 = [1, 32, mh, mw] mask "prototypes".
async function segmentYolo(image) {
  const S = seg.size;
  const { width: w, height: h } = image;
  const r = Math.min(S / w, S / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const px = (S - nw) >> 1, py = (S - nh) >> 1;
  const small = await image.clone().resize(nw, nh);
  const input = new Float32Array(3 * S * S).fill(114 / 255); // grey letterbox bars
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const s = (y * nw + x) * 3, d = (y + py) * S + x + px;
      for (let c = 0; c < 3; c++) input[c * S * S + d] = small.data[s + c] / 255;
    }
  }
  const { inputNames, outputNames } = seg.model.sessions.model;
  const out = await seg.model({ [inputNames[0]]: new Tensor('float32', input, [1, 3, S, S]) });
  const det = out[outputNames[0]], proto = out[outputNames[1]];
  const [, C, N] = det.dims;
  const [, K, mh, mw] = proto.dims;
  const nc = C - 4 - K;
  const D = det.data, P = proto.data;

  let cand = [];
  for (let i = 0; i < N; i++) {
    let best = 0, cls = -1;
    for (const id of seg.ids) {
      const s = D[(4 + id) * N + i];
      if (s > best) { best = s; cls = id; }
    }
    if (best < 0.35) continue;
    const cx = D[i], cy = D[N + i], bw = D[2 * N + i], bh = D[3 * N + i];
    cand.push({ i, cls, score: best, b: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  cand.sort((a, b) => b.score - a.score);
  const iou = (a, b) => {
    const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (iw <= 0 || ih <= 0) return 0;
    const inter = iw * ih;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  };
  const keep = [];
  for (const c of cand) if (!keep.some((k) => iou(k.b, c.b) > 0.5)) keep.push(c);

  const found = [];
  for (const c of keep.slice(0, 12)) {
    // Low-res mask for this car = sigmoid(sum of prototypes x its 32 weights).
    const m = new Float32Array(mh * mw);
    for (let k = 0; k < K; k++) {
      const wk = D[(4 + nc + k) * N + c.i];
      const off = k * mh * mw;
      for (let j = 0; j < m.length; j++) m[j] += wk * P[off + j];
    }
    // Back to photo pixels, inside the box only, with smooth (bilinear) edges.
    const x0 = Math.max(0, Math.floor((c.b[0] - px) / r)), y0 = Math.max(0, Math.floor((c.b[1] - py) / r));
    const x1 = Math.min(w - 1, Math.ceil((c.b[2] - px) / r)), y1 = Math.min(h - 1, Math.ceil((c.b[3] - py) / r));
    const mask = new Uint8Array(w * h);
    const sx = mw / S, sy = mh / S;
    for (let y = y0; y <= y1; y++) {
      const fy = Math.min(mh - 1.001, Math.max(0, (y * r + py) * sy - 0.5));
      const iy = fy | 0, ty = fy - iy;
      for (let x = x0; x <= x1; x++) {
        const fx = Math.min(mw - 1.001, Math.max(0, (x * r + px) * sx - 0.5));
        const ix = fx | 0, tx = fx - ix;
        const a = iy * mw + ix;
        const v = (m[a] * (1 - tx) + m[a + 1] * tx) * (1 - ty) + (m[a + mw] * (1 - tx) + m[a + mw + 1] * tx) * ty;
        if (v > 0) mask[y * w + x] = 255; // logit > 0 means probability > 50%
      }
    }
    const bb = boxOf(mask, w, h);
    if (bb.area) found.push({ label: seg.names[c.cls], score: c.score, mask, ...bb });
  }
  return { found, tiny: 0 };
}

// ---------- step 2: CLIP ----------
async function identifyAll(image, found) {
  const { width: w, height: h } = image;
  let t = performance.now();
  const processor = await use('clipProc');
  const vision = await use('vision');
  tick('load CLIP', t);
  const out = [];
  for (const f of found) {
    t = performance.now();
    const box = f.box;
    const padX = (box[2] - box[0]) * 0.06, padY = (box[3] - box[1]) * 0.06;
    const crop = await image.clone().crop([
      Math.max(0, Math.floor(box[0] - padX)), Math.max(0, Math.floor(box[1] - padY)),
      Math.min(w - 1, Math.ceil(box[2] + padX)), Math.min(h - 1, Math.ceil(box[3] + padY)),
    ]);
    const { image_embeds } = await vision(await processor(crop));
    const img = unit(image_embeds.data);
    image_embeds.dispose?.();

    const p = softmaxSim(img, carEmb);
    const guesses = p.map((v, i) => ({ i, p: v })).sort((a, b) => b.p - a.p).slice(0, 6);
    // How sure are we of the brand? Add up every model of each make.
    const byMake = {};
    p.forEach((v, i) => { byMake[CARS[i].make] = (byMake[CARS[i].make] || 0) + v; });
    const makes = Object.entries(byMake).map(([make, v]) => ({ make, p: v })).sort((a, b) => b.p - a.p).slice(0, 3);

    const eras = erasFor(CARS[guesses[0].i]);
    const ep = softmaxSim(img, eraEmb.get(guesses[0].i));
    const ei = ep.indexOf(Math.max(...ep));

    // Real car, or a cartoon / toy / drawing / game render?
    const rp = softmaxSim(img, realEmb);
    const kinds = {};
    rp.forEach((v, i) => { kinds[REALITY[i].key] = (kinds[REALITY[i].key] || 0) + v; });
    const fake = Object.entries(kinds).filter(([k]) => k !== 'real').sort((a, b) => b[1] - a[1])[0];
    const unreal = fake && fake[1] > 0.6 ? REALITY.find((r) => r.key === fake[0]).says : '';

    // Cut off by the edge of the photo? (Box touches two or more edges, or fills almost all of it.)
    const edges = (box[0] <= 2) + (box[1] <= 2) + (box[2] >= w - 3) + (box[3] >= h - 3);
    const cut = edges >= 2 && (box[2] - box[0]) * (box[3] - box[1]) > w * h * 0.25;

    tick('identify car', t);
    out.push({ guesses, makes, years: eras[ei], yearsP: ep[ei], cond: softmaxSim(img, condEmb), body: softmaxSim(img, bodyEmb), unreal, cut: cut && !f.whole, whole: !!f.whole });
  }
  await done('vision');
  return out;
}

// Nothing detected: ask CLIP whether the picture as a whole shows a car. If it does, treat the
// middle of the photo as the car, let SAM trace the main object there, and scan that.
async function wholePhoto(image) {
  const { width: w, height: h } = image;
  const processor = await use('clipProc');
  const vision = await use('vision');
  const { image_embeds } = await vision(await processor(image));
  const img = unit(image_embeds.data);
  image_embeds.dispose?.();
  await done('vision');
  const gp = softmaxSim(img, gateEmb);
  const pCar = gp.reduce((a, v, i) => a + (GATE[i].car ? v : 0), 0);
  if (pCar < 0.6) return [];
  const b = [Math.round(w * 0.05), Math.round(h * 0.05), Math.round(w * 0.95), Math.round(h * 0.95)];
  const k = { b, label: 'car', score: pCar };
  const boxMask = (q) => {
    const mask = new Uint8Array(w * h);
    for (let y = q.b[1]; y <= q.b[3]; y++) mask.fill(255, y * w + q.b[0], y * w + q.b[2] + 1);
    return { label: q.label, score: q.score, mask, ...boxOf(mask, w, h), whole: true };
  };
  if (lite) return [boxMask(k)];
  try {
    const [f] = await traceOutlines(image, [k], boxMask);
    return [{ ...f, whole: true }];
  } catch {
    await done('sam');
    return [boxMask(k)];
  }
}

// ---------- one photo ----------
async function scan(m) {
  const t0 = performance.now();
  const image = new RawImage(m.rgba, m.w, m.h, 4).rgb();
  T.length = 0;
  const res = seg.kind === 'yolo' ? await segmentYolo(image) : await segmentDetr(image);
  // Ignore specks (cars far down the street), biggest first.
  let found = res.found.filter((f) => f.area > m.w * m.h * 0.012);
  const tiny = res.tiny + res.found.length - found.length;
  if (!found.length && !tiny && seg.kind === 'detr') found = await wholePhoto(image);
  found = found.sort((a, b) => b.area - a.area).slice(0, maxCars);
  const tSeg = performance.now() - t0;
  post(
    { type: 'masks', id: m.id, w: m.w, h: m.h, ms: tSeg, tiny, cars: found.map((f) => ({ label: f.label, score: f.score, box: f.box, mask: f.mask })) },
    found.map((f) => f.mask.buffer),
  );
  if (found.length) {
    const results = await identifyAll(image, found);
    results.forEach((r, i) => post({ type: 'car', id: m.id, index: i, ...r }));
  }
  post({ type: 'done', id: m.id, ms: performance.now() - t0, segMs: tSeg, count: found.length, steps: T.slice() });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'load') return load(m);
  if (m.type === 'scan') {
    if (!carEmb) return post({ type: 'fail', id: m.id, message: 'not ready' });
    try {
      await scan(m);
    } catch (err) {
      const msg = String(err?.message || err);
      // Free everything so the next try has the best chance.
      for (const k of Object.keys(live)) { try { await live[k].dispose?.(); } catch { /* */ } delete live[k]; }
      post({ type: 'fail', id: m.id, message: msg, memory: /memory|allocat|RangeError|OOM|bad_alloc/i.test(msg) });
    }
  }
};
