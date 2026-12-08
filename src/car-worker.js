// Runs the AI off the main thread so the camera and the HUD stay smooth.
// Three steps per photo:
//   1. find and cut out every vehicle (segmentation)
//   2. ask CLIP which car on our list it looks most like, and roughly which years
//   3. ask CLIP what shape it is in
// Models are fetched from Hugging Face the first time and cached by the browser.
// Everything runs on WebAssembly (CPU): slower than a GPU, but it behaves the same everywhere.
import {
  env, pipeline, AutoModel, AutoTokenizer, AutoProcessor, SamModel,
  CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage, Tensor,
} from '@huggingface/transformers';
import { CARS, CONDITIONS, carPrompt, erasFor, eraPrompt } from './catalog.js';

// Finding the car is two models: DETR draws a box round every vehicle, then SlimSAM
// traces the exact outline inside each box. (DETR's panoptic mode was tried first and
// missed obvious cars on bright, open backgrounds; boxes + SAM is far more reliable.)
const DET_MODEL = 'Xenova/detr-resnet-50'; // Apache-2.0, ~45 MB quantized
const SAM_MODEL = 'Xenova/slimsam-77-uniform'; // Apache-2.0, ~10 MB quantized
const CLIP_MODEL = 'Xenova/clip-vit-base-patch32'; // MIT, ~150 MB quantized (text + vision)
// Optional: a YOLO-seg ONNX exported by notebooks/train_car_scanner.ipynb.
// If public/models/car-seg/config.json exists, it replaces DETR (smaller and much faster).
const LOCAL_SEG = 'car-seg';
const VEHICLES = new Set(['car', 'truck']); // COCO calls pickups "truck"
let maxCars = 8; // the page lowers this on phones
let lite = false; // after a crash: skip the outline tracer and use plain boxes

env.allowLocalModels = false;
// On the deployed site, models come through our own /hf/ pass-through (see worker/index.js),
// because Hugging Face blocks browser downloads from *.workers.dev. Local dev goes direct.
if (!/^(localhost|127\.0\.0\.1)$/.test(self.location.hostname)) env.remoteHost = self.location.origin + '/hf/';

let seg = null; // { kind: 'detr' | 'yolo', ... }
let tokenizer, textModel, processor, visionModel;
let carEmb = null, condEmb = null;
const eraEmb = new Map();

const post = (m, t) => self.postMessage(m, t || []);
const progress = (p) => {
  if (p.status === 'progress' && p.total) post({ type: 'progress', file: `${p.name}/${p.file}`, loaded: p.loaded, total: p.total });
};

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

async function loadSeg() {
  const cfg = await findLocalSeg();
  if (cfg) {
    post({ type: 'stage', text: 'Loading your YOLO car finder…' });
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    try {
      const model = await AutoModel.from_pretrained(LOCAL_SEG, { device: 'wasm', dtype: 'fp32', progress_callback: progress });
      const ids = Object.entries(cfg.id2label).filter(([, n]) => VEHICLES.has(n)).map(([i]) => +i);
      if (!ids.length) throw new Error('the local model has no car or truck class');
      seg = { kind: 'yolo', model, ids, names: cfg.id2label, size: cfg.imgsz || 640 };
      return;
    } catch (err) {
      // A broken local model should not take the whole app down: fall back to DETR.
      post({ type: 'note', text: 'Local YOLO model failed, using DETR: ' + String(err?.message || err) });
    } finally {
      env.allowLocalModels = false;
      env.allowRemoteModels = true;
    }
  }
  post({ type: 'stage', text: 'Loading the car finder…' });
  const opts = { device: 'wasm', dtype: 'q8', progress_callback: progress };
  const det = await pipeline('object-detection', DET_MODEL, opts);
  if (lite) { seg = { kind: 'detr', det }; return; }
  post({ type: 'stage', text: 'Loading the outline tracer…' });
  const sam = await SamModel.from_pretrained(SAM_MODEL, opts);
  const samProc = await AutoProcessor.from_pretrained(SAM_MODEL, { progress_callback: progress });
  seg = { kind: 'detr', det, sam, samProc };
}

async function embedText(texts) {
  const out = [];
  for (let i = 0; i < texts.length; i += 16) {
    const inputs = tokenizer(texts.slice(i, i + 16), { padding: true, truncation: true });
    const { text_embeds } = await textModel(inputs);
    const d = text_embeds.dims[1];
    for (let r = 0; r < text_embeds.dims[0]; r++) out.push(unit(text_embeds.data.slice(r * d, (r + 1) * d)));
    text_embeds.dispose?.();
  }
  return out;
}

// The sentences CLIP compares photos against never change, so their embeddings are worked out
// once, saved in the browser's cache, and the ~60 MB text half of CLIP is never loaded again.
// On a phone that is the difference between fitting in memory and the tab being killed.
const EMB_KEY = '/car-scan-text-embeddings-v1-' + CARS.length;
async function textEmbeddings() {
  const prompts = [
    ...CARS.map(carPrompt),
    ...CONDITIONS.map((c) => c.prompt),
    ...CARS.flatMap((c) => erasFor(c).map((e) => eraPrompt(c, e))),
  ];
  let flat = null;
  try {
    const hit = await (await caches.open('car-scan')).match(EMB_KEY);
    if (hit) flat = new Float32Array(await hit.arrayBuffer());
  } catch { /* no Cache Storage (private mode): just recompute */ }
  if (!flat || flat.length !== prompts.length * 512) {
    post({ type: 'stage', text: `Teaching it ${CARS.length} cars (first time only)…` });
    tokenizer = await AutoTokenizer.from_pretrained(CLIP_MODEL, { progress_callback: progress });
    textModel = await CLIPTextModelWithProjection.from_pretrained(CLIP_MODEL, { device: 'wasm', dtype: 'q8', progress_callback: progress });
    const embs = await embedText(prompts);
    await textModel.dispose?.();
    textModel = tokenizer = null;
    flat = new Float32Array(prompts.length * 512);
    embs.forEach((e, i) => flat.set(e, i * 512));
    try { await (await caches.open('car-scan')).put(EMB_KEY, new Response(flat.buffer.slice(0))); } catch { /* fine */ }
  }
  const row = (i) => flat.subarray(i * 512, (i + 1) * 512);
  let k = 0;
  carEmb = CARS.map(() => row(k++));
  condEmb = CONDITIONS.map(() => row(k++));
  CARS.forEach((c, i) => eraEmb.set(i, erasFor(c).map(() => row(k++))));
}

async function load(opts = {}) {
  try {
    lite = !!opts.lite;
    if (opts.maxCars) maxCars = opts.maxCars;
    // Text first, then throw that model away, so it never sits in memory next to the others.
    await textEmbeddings();
    await loadSeg();
    post({ type: 'stage', text: 'Loading the car expert (CLIP)…' });
    processor = await AutoProcessor.from_pretrained(CLIP_MODEL, { progress_callback: progress });
    visionModel = await CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL, { device: 'wasm', dtype: 'q8', progress_callback: progress });
    post({ type: 'ready', segmenter: seg.kind, lite });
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
  const raw = await seg.det(image, { threshold: 0.5, percentage: false });
  // DETR often reports one vehicle as both "car" and "truck": keep the most confident box.
  const boxes = [];
  for (const d of raw.filter((d) => VEHICLES.has(d.label)).sort((a, b) => b.score - a.score)) {
    const b = [d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax].map(Math.round);
    if ((b[2] - b[0]) * (b[3] - b[1]) < w * h * 0.012) continue;
    if (boxes.some((k) => iouBox(k.b, b) > 0.6)) continue;
    boxes.push({ b, label: d.label, score: d.score });
    if (boxes.length === maxCars) break;
  }
  if (!boxes.length) return [];
  const boxMask = (k) => {
    const mask = new Uint8Array(w * h);
    for (let y = k.b[1]; y <= k.b[3]; y++) mask.fill(255, y * w + k.b[0], y * w + k.b[2] + 1);
    return { label: k.label, score: k.score, mask, ...boxOf(mask, w, h) };
  };
  if (!seg.sam) return boxes.map(boxMask);

  // One SAM pass for the whole photo. This ONNX build of SlimSAM ignores box prompts, so each car
  // is described by 5 points in a cross over the middle of its box. (A single centre point made
  // SAM pick out just a door: on a real test it outlined 2% of the car; 5 points got ~70% of the
  // box, the whole car, at 0.99 confidence.)
  const cross = (b) => {
    const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, bw = b[2] - b[0], bh = b[3] - b[1];
    return [[cx - bw * 0.25, cy], [cx, cy], [cx + bw * 0.25, cy], [cx, cy - bh * 0.2], [cx, cy + bh * 0.2]];
  };
  const inputs = await seg.samProc(image, {
    input_points: [boxes.map((k) => cross(k.b))],
    input_labels: [boxes.map(() => [1, 1, 1, 1, 1])],
  });
  const emb = await seg.sam.get_image_embeddings(inputs);
  const out = await seg.sam({ ...emb, input_points: inputs.input_points, input_labels: inputs.input_labels });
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
  const masks = (await seg.samProc.post_process_masks(new Tensor('float32', pick, [1, B, 1, mh, mw]), inputs.original_sizes, inputs.reshaped_input_sizes))[0];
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
  return found;
}

// ---------- steps 2 and 3: CLIP ----------
async function identify(image, box) {
  const { width: w, height: h } = image;
  const padX = (box[2] - box[0]) * 0.06, padY = (box[3] - box[1]) * 0.06;
  const crop = await image.clone().crop([
    Math.max(0, Math.floor(box[0] - padX)), Math.max(0, Math.floor(box[1] - padY)),
    Math.min(w - 1, Math.ceil(box[2] + padX)), Math.min(h - 1, Math.ceil(box[3] + padY)),
  ]);
  const { image_embeds } = await visionModel(await processor(crop));
  const img = unit(image_embeds.data);

  const p = softmaxSim(img, carEmb);
  const guesses = p.map((v, i) => ({ i, p: v })).sort((a, b) => b.p - a.p).slice(0, 3);

  const car = CARS[guesses[0].i];
  const eras = erasFor(car);
  const ep = softmaxSim(img, eraEmb.get(guesses[0].i));
  const ei = ep.indexOf(Math.max(...ep));

  return { guesses, years: eras[ei], yearsP: ep[ei], cond: softmaxSim(img, condEmb) };
}

// ---------- one photo ----------
async function scan(m) {
  const t0 = performance.now();
  const image = new RawImage(m.rgba, m.w, m.h, 4).rgb();
  let found = seg.kind === 'yolo' ? await segmentYolo(image) : await segmentDetr(image);
  // Ignore specks (cars far down the street), biggest first.
  found = found.filter((f) => f.area > m.w * m.h * 0.012).sort((a, b) => b.area - a.area).slice(0, maxCars);
  const tSeg = performance.now() - t0;
  post(
    { type: 'masks', id: m.id, w: m.w, h: m.h, ms: tSeg, cars: found.map((f) => ({ label: f.label, score: f.score, box: f.box, mask: f.mask })) },
    found.map((f) => f.mask.buffer),
  );
  for (let i = 0; i < found.length; i++) {
    const r = await identify(image, found[i].box);
    post({ type: 'car', id: m.id, index: i, ...r });
  }
  post({ type: 'done', id: m.id, ms: performance.now() - t0, segMs: tSeg, count: found.length });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'load') return load(m);
  if (m.type === 'scan') {
    if (!carEmb) return post({ type: 'fail', id: m.id, message: 'not ready' });
    try {
      await scan(m);
    } catch (err) {
      post({ type: 'fail', id: m.id, message: String(err?.message || err) });
    }
  }
};
