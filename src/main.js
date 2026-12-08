import '@fontsource/barlow/latin-400.css';
import '@fontsource/barlow/latin-500.css';
import '@fontsource/barlow/latin-600.css';
import '@fontsource/barlow-condensed/latin-600.css';
import '@fontsource/barlow-condensed/latin-700.css';
import '@fontsource/barlow-condensed/latin-800.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/ibm-plex-mono/latin-500.css';
import './style.css';
import { CARS, CONDITIONS, GRADES, CURRENCY, carName, estimate, estimateMany, describe, money } from './catalog.js';
import { DEMOS } from './demos.js';

const $ = (id) => document.getElementById(id);
const app = $('app'), video = $('vid'), frame = $('frame');
const shot = $('shot'), fx = $('fx'), blur = $('blur'), card = $('card');
// Phones get less: iPhone Safari kills a tab that uses too much memory.
const PHONE = /iPhone|iPad|iPod|Android/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
// Crash guard: a flag is set while the AI loads or scans and cleared when it finishes.
// If the page is opened again with the flag still set, the last run was killed, so go lighter.
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
let LITE = store.get('cs-busy') === '1';
let MAX_SIDE = LITE ? 512 : PHONE ? 720 : 960; // photos are shrunk to this before the AI sees them
let MAX_CARS = LITE ? 3 : PHONE ? 5 : 8;
const busy = (on) => store.set('cs-busy', on ? '1' : '0');
const PINK = '#ff4f8b', TEAL = '#38c6c0';
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const pct = (p) => Math.round(p * 100) + '%';

function setStat(s) { $('stat').textContent = s; }

// ---------- the AI worker (loaded only once you enter the scanner) ----------
let worker = null, ready = false, broken = false, segName = '';
let waiting = false; // a photo is frozen and waiting for the models to finish loading

function startWorker() {
  if (worker) return;
  worker = new Worker(new URL('./car-worker.js', import.meta.url), { type: 'module' });
  const files = {};
  let stage = 'Loading the AI…';
  $('load').hidden = false;
  setStat('loading the AI…');
  const fail = (message) => {
    broken = true;
    $('load').hidden = false;
    $('loadMsg').textContent = 'The AI could not start in this browser.';
    $('loadSub').textContent = (/fetch|network|load failed/i.test(message) ? 'The AI models could not be downloaded. Check your connection. ' : message + ' ') + 'Reload the page to try again.';
    setStat('AI failed to load');
    syncButtons();
  };
  worker.onerror = (e) => (ready ? recover('The AI stopped unexpectedly.') : fail(e.message || 'The worker script failed to load.'));
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'progress') {
      files[m.file] = [m.loaded, m.total];
      let a = 0, b = 0;
      for (const [l, t] of Object.values(files)) { a += l; b += t; }
      $('loadBar').style.width = ((a / b) * 100).toFixed(1) + '%';
      $('loadMsg').textContent = `${stage} ${(a / 1e6).toFixed(0)} / ${(b / 1e6).toFixed(0)} MB`;
    } else if (m.type === 'stage') {
      stage = m.text;
      $('loadMsg').textContent = stage;
    } else if (m.type === 'note') {
      console.warn(m.text);
    } else if (m.type === 'ready') {
      ready = true;
      busy(false);
      segName = m.segmenter === 'yolo' ? 'YOLO' : m.lite ? 'DETR' : 'DETR + SAM';
      $('load').hidden = true;
      setStat(LITE ? 'light mode: the last run ran out of memory' : `ready · ${segName} + CLIP on your device`);
      syncButtons();
      if (waiting) { waiting = false; runScan(); }
    } else if (m.type === 'error') {
      fail(m.message);
    } else if (m.id === scanId) {
      if (m.type === 'masks') onMasks(m);
      else if (m.type === 'car') onCar(m);
      else if (m.type === 'done') onDone(m);
      else if (m.type === 'fail') onFail(m);
    }
  };
  busy(true);
  // One model in memory at a time, on every device. Measured on a laptop: 7.4 s per scan this way
  // vs 33 s with all of them loaded together (memory pressure), and it is what keeps phones alive.
  worker.postMessage({ type: 'load', lite: LITE, lowMem: true, phone: PHONE, maxCars: MAX_CARS });
}

// If the AI runs out of memory mid-scan, restart it in light mode and try the same photo again,
// instead of leaving the person with a dead page. Only once: after that, say so plainly.
let recovered = false;
function recover(why) {
  scanning = false;
  if (recovered || LITE) {
    busy(false);
    setStat('scan failed');
    showCard('Too much for this device', why + ' Try a photo with fewer cars, or close other tabs and reload.');
    syncButtons();
    return;
  }
  recovered = true;
  LITE = true;
  MAX_SIDE = 512;
  MAX_CARS = 3;
  worker.terminate();
  worker = null;
  ready = false;
  setStat('ran out of memory · retrying in light mode…');
  waiting = !!shotSize;
  if (shotSize) {
    // Shrink the frozen photo to the light-mode size before retrying.
    const k = Math.min(1, MAX_SIDE / Math.max(shotSize.w, shotSize.h));
    if (k < 1) {
      const c = document.createElement('canvas');
      c.width = shot.width; c.height = shot.height;
      c.getContext('2d').drawImage(shot, 0, 0);
      freeze(c, 0, 0, c.width, c.height);
    }
  }
  startWorker();
}

// ---------- camera ----------
let stream = null, facing = 'environment';
async function startCamera() {
  stopCamera();
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = stream;
  await video.play().catch(() => {});
}
function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}
function goLive() {
  clearScan();
  frame.hidden = true;
  app.classList.add('live');
  if (ready) setStat('aim at a car, then tap Scan');
  syncButtons();
}
async function openCamera() {
  enter();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('no camera API');
    await startCamera();
    goLive();
  } catch (e) {
    stopCamera();
    $('gateTitle').textContent = 'No camera here';
    $('gateText').textContent = `This device has no camera we can use, or access was blocked (${e?.name || 'error'}). A photo of a car works just as well.`;
    $('gate').hidden = false;
    syncButtons();
  }
}

// What you see in the viewfinder (the video is cropped to fill the screen) is what gets scanned.
function grabVideo() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return false;
  const r = $('stage').getBoundingClientRect();
  const ta = r.width / r.height, va = vw / vh;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (va > ta) { sw = vh * ta; sx = (vw - sw) / 2; } else { sh = vw / ta; sy = (vh - sh) / 2; }
  freeze(video, sx, sy, sw, sh);
  return true;
}

async function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  enter();
  $('gate').hidden = true;
  let src;
  try {
    src = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    src = await new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error('bad image'));
      im.src = URL.createObjectURL(file);
    }).catch(() => null);
  }
  if (!src) return setStat('could not read that picture');
  freeze(src, 0, 0, src.width, src.height);
  src.close?.(); // a full-size phone photo can be ~50 MB decoded: let it go as soon as it is shrunk
}
async function loadUrl(url) {
  const blob = await fetch(url).then((r) => r.blob());
  return loadFile(new File([blob], 'demo.jpg', { type: blob.type || 'image/jpeg' }));
}

// ---------- one scan ----------
let scanId = 0, scanning = false, t0 = 0;
let cars = [], sel = 0, shotSize = null;

function clearScan() {
  scanId++;
  scanning = false;
  waiting = false;
  cars = [];
  shotSize = null;
  $('targets').textContent = '';
  card.hidden = true;
  app.classList.remove('has-card');
}

function freeze(src, sx, sy, sw, sh) {
  clearScan();
  const k = Math.min(1, MAX_SIDE / Math.max(sw, sh));
  const w = Math.max(2, Math.round(sw * k)), h = Math.max(2, Math.round(sh * k));
  shot.width = fx.width = w;
  shot.height = fx.height = h;
  shot.getContext('2d', { willReadFrequently: true }).drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
  blur.width = 48;
  blur.height = Math.max(2, Math.round((48 * h) / w));
  blur.getContext('2d').drawImage(shot, 0, 0, blur.width, blur.height);
  shotSize = { w, h };
  app.classList.remove('live');
  frame.hidden = false;
  layout(true);
  if (ready) runScan();
  else if (!broken) { waiting = true; $('load').hidden = false; }
  syncButtons();
}

function runScan() {
  const { w, h } = shotSize;
  const rgba = shot.getContext('2d').getImageData(0, 0, w, h).data;
  scanning = true;
  t0 = performance.now();
  setStat('looking for vehicles…');
  syncButtons();
  busy(true);
  worker.postMessage({ type: 'scan', id: scanId, rgba, w, h }, [rgba.buffer]);
}

function onMasks(m) {
  cars = m.cars.map((c) => ({ ...c, ...layers(c.mask, c.box, m.w, m.h), result: null }));
  sel = 0;
  const box = $('targets');
  box.textContent = '';
  cars.forEach((c, i) => {
    const el = document.createElement('div');
    el.className = 'target';
    el.style.cssText = `left:${(c.box[0] / m.w) * 100}%;top:${(c.box[1] / m.h) * 100}%;width:${((c.box[2] - c.box[0]) / m.w) * 100}%;height:${((c.box[3] - c.box[1]) / m.h) * 100}%;animation-delay:${i * 90}ms`;
    el.innerHTML = `<i></i><i></i><i></i><i></i><em>Target ${String(i + 1).padStart(2, '0')}</em>`;
    box.append(el);
    c.el = el;
  });
  setStat(cars.length ? `${cars.length} vehicle${cars.length === 1 ? '' : 's'} locked · identifying…` : 'no vehicle found');
  if (!cars.length && m.tiny) showCard('Too far away', `Spotted ${m.tiny === 1 ? 'a vehicle' : m.tiny + ' vehicles'}, but too small to read. Get closer so the car fills more of the frame.`);
  else showCard();
}
function onCar(m) {
  const c = cars[m.index];
  if (!c) return;
  c.result = m;
  if (m.index === sel) showCard();
}
function onDone(m) {
  if (m.steps) console.info('[car-scan] ' + (m.ms / 1000).toFixed(1) + ' s: ' + m.steps.join(' · '));
  scanning = false;
  busy(false);
  if (m.count) setStat(`${m.count} vehicle${m.count === 1 ? '' : 's'} · ${(m.ms / 1000).toFixed(1)} s · ${segName} + CLIP`);
  syncButtons();
}
function onFail(m) {
  if (m.memory) return recover('This device ran out of memory.');
  scanning = false;
  busy(false);
  setStat('scan failed: ' + m.message);
  if (!cars.length) { cars = []; showCard('Scan failed', 'Something went wrong while scanning. Try another photo.'); }
  syncButtons();
}

// ---------- the mask overlay ----------
// From the AI's yes/no mask we build three small pictures per car, once:
// a tinted fill, a thin outline, and the plain mask (used to clip the moving scan line).
// Each car's tint and outline are kept as small canvases the size of its box, not the whole
// photo: full-size ones (6 per car) added up to well over 100 MB with several cars on a phone.
function layers(mask, box, w, h) {
  const T = w > 700 ? 2 : 1; // rim thickness, so it survives being scaled to the screen
  const ox = Math.max(0, box[0] - T), oy = Math.max(0, box[1] - T);
  const bw = Math.min(w - 1, box[2] + T) - ox + 1, bh = Math.min(h - 1, box[3] + T) - oy + 1;
  const mk = () => { const c = document.createElement('canvas'); c.width = bw; c.height = bh; return c; };
  const alpha = mk(), edge = mk();
  const a = new ImageData(bw, bh), e = new ImageData(bw, bh);
  const on = (x, y) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] > 0;
  const rim = new Uint8Array(bw * bh);
  for (let y = box[1]; y <= box[3]; y++) {
    for (let x = box[0]; x <= box[2]; x++) {
      if (!mask[y * w + x]) continue;
      const j = (y - oy) * bw + (x - ox), i = j * 4;
      a.data[i] = a.data[i + 1] = a.data[i + 2] = a.data[i + 3] = 255;
      if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) rim[j] = 1;
    }
  }
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      let hit = false;
      for (let dy = -T; dy <= T && !hit; dy++) {
        for (let dx = -T; dx <= T; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < bw && yy < bh && rim[yy * bw + xx]) { hit = true; break; }
        }
      }
      if (hit) { const i = (y * bw + x) * 4; e.data[i] = e.data[i + 1] = e.data[i + 2] = e.data[i + 3] = 255; }
    }
  }
  alpha.getContext('2d').putImageData(a, 0, 0);
  edge.getContext('2d').putImageData(e, 0, 0);
  const paint = (color, shape) => {
    const c = mk(), g = c.getContext('2d');
    g.fillStyle = color;
    g.fillRect(0, 0, bw, bh);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(shape, 0, 0);
    return c;
  };
  return { ox, oy, alpha, fillSel: paint(PINK, alpha), fillDim: paint(TEAL, alpha), edgeSel: paint(PINK, edge), edgeDim: paint(TEAL, edge) };
}

const tmp = document.createElement('canvas'); // scratch canvas for the scan line
function drawFx(t) {
  requestAnimationFrame(drawFx);
  if (frame.hidden || !shotSize) return;
  const { w, h } = shotSize;
  const g = fx.getContext('2d');
  g.clearRect(0, 0, w, h);
  cars.forEach((c, i) => {
    const on = i === sel;
    g.globalCompositeOperation = 'source-over';
    g.shadowBlur = 0;
    g.globalAlpha = on ? 0.26 : 0.16;
    g.drawImage(on ? c.fillSel : c.fillDim, c.ox, c.oy);
    if (!c.result && scanning && !calm) {
      // A bright line sweeping down the car while CLIP is thinking.
      const aw = c.alpha.width, ah = c.alpha.height;
      if (tmp.width !== aw || tmp.height !== ah) { tmp.width = aw; tmp.height = ah; }
      const q = tmp.getContext('2d');
      const band = Math.max(14, ah * 0.16), thick = Math.max(2, band * 0.12);
      const y = -band + ((t / 1100) % 1) * (ah + band);
      q.globalCompositeOperation = 'source-over';
      q.clearRect(0, 0, aw, ah);
      q.fillStyle = 'rgba(255,255,255,.9)';
      q.fillRect(0, y + band - thick, aw, thick);
      q.globalCompositeOperation = 'destination-in';
      q.drawImage(c.alpha, 0, 0);
      g.globalAlpha = 1;
      g.globalCompositeOperation = 'lighter';
      g.drawImage(tmp, c.ox, c.oy);
      g.globalCompositeOperation = 'source-over';
    }
    g.globalAlpha = on ? 1 : 0.8;
    g.drawImage(on ? c.edgeSel : c.edgeDim, c.ox, c.oy);
  });
  g.globalAlpha = 1;
  g.shadowBlur = 0;
}
requestAnimationFrame(drawFx);

fx.addEventListener('click', (e) => {
  if (!shotSize || cars.length < 2) return;
  const r = fx.getBoundingClientRect();
  const x = Math.floor(((e.clientX - r.left) / r.width) * shotSize.w), y = Math.floor(((e.clientY - r.top) / r.height) * shotSize.h);
  const hit = cars.findIndex((c) => c.mask[y * shotSize.w + x] > 0);
  if (hit >= 0 && hit !== sel) { sel = hit; showCard(); }
});

// ---------- the card ----------
let countRaf = 0;
function countUp(to) {
  cancelAnimationFrame(countRaf);
  const el = $('price');
  el.classList.remove('pop');
  if (calm) { el.textContent = money(to); return; }
  const start = performance.now(), dur = 1300;
  const step = (now) => {
    const k = Math.min(1, (now - start) / dur);
    // Fast at first, then slowing down, like a till counting up.
    el.textContent = money(to * (1 - Math.pow(1 - k, 4)));
    if (k < 1) countRaf = requestAnimationFrame(step);
    else { el.textContent = money(to); el.classList.add('pop'); }
  };
  countRaf = requestAnimationFrame(step);
}

function showCard(title, text) {
  cars.forEach((c, i) => c.el?.classList.toggle('sel', i === sel));
  const c = cars[sel];
  card.classList.remove('busy', 'warn', 'empty');
  const blank = () => {
    cancelAnimationFrame(countRaf);
    $('vSub').textContent = $('vAlts').textContent = $('cWhy').textContent = $('range').textContent = '';
    $('cGrade').textContent = '—';
    $('price').textContent = '$ —';
    $('vBar').style.width = '0';
    $('cPips').querySelectorAll('i').forEach((p) => p.classList.remove('on'));
  };
  $('cardIdx').textContent = cars.length > 1 ? `${sel + 1} of ${cars.length} · tap a car to switch` : '';
  if (!c) {
    card.classList.add('empty', 'warn');
    $('cardTag').textContent = title || 'No vehicle in sight';
    $('vName').textContent = 'Nothing to scan';
    blank();
    $('vSub').textContent = text || 'No car or truck found in this picture. Get the whole vehicle in frame and try again.';
  } else if (!c.result) {
    card.classList.add('busy');
    $('cardTag').textContent = 'Analyzing…';
    $('vName').textContent = c.label === 'car' ? 'Vehicle' : c.label;
    blank();
    $('vSub').textContent = 'Comparing against ' + CARS.length + ' cars';
  } else {
    const r = c.result;
    const d = describe(r);
    const ci = r.cond.indexOf(Math.max(...r.cond));
    const cond = CONDITIONS[ci], grade = GRADES[cond.grade];
    const cut = r.cut ? ' · part of it is out of frame' : r.whole ? ' · read from the whole photo' : '';
    card.classList.toggle('warn', d.tier !== 'exact');
    if (d.tier === 'unreal') {
      // A cartoon, toy, drawing or game render: play along, but no price.
      $('cardTag').textContent = 'Not road legal';
      $('vName').textContent = c.label === 'truck' ? 'Not a real truck' : 'Not a real car';
      blank();
      $('vSub').textContent = `Looks like ${d.says}. No street value for that one.`;
      $('vAlts').textContent = 'Point it at a real car to get a value.';
      $('range').textContent = '';
      $('price').textContent = '$ —';
    } else {
      let est, name, sub, matchText, alts = [];
      if (d.tier === 'exact') {
        const [y0, y1] = r.years;
        name = carName(d.car);
        sub = `${y0 === y1 ? y0 : `${y0}–${y1}`} · ${d.car.kind}`;
        matchText = 'match ' + pct(d.p);
        alts = r.guesses.slice(1, 3).filter((g) => g.p >= 0.05).map((g) => `${carName(CARS[g.i])} ${pct(g.p)}`);
        est = estimate(d.car, r.years, cond.grade);
      } else if (d.tier === 'make') {
        name = d.make;
        sub = 'brand looks clear · exact model unsure';
        matchText = 'brand ' + pct(d.p);
        alts = d.pool.slice(0, 3).map((g) => `${carName(CARS[g.i])} ${pct(g.p)}`);
        est = estimateMany(d.pool.map((g) => g.i), null, cond.grade);
      } else {
        name = d.body.label;
        sub = 'model unsure · priced as a typical ' + d.body.label.toLowerCase();
        matchText = 'shape ' + pct(d.p);
        alts = r.guesses.slice(0, 2).filter((g) => g.p >= 0.08).map((g) => `${carName(CARS[g.i])} ${pct(g.p)}`);
        est = estimateMany(d.pool, null, cond.grade);
      }
      $('cardTag').textContent = d.tier === 'exact' ? 'Vehicle scanned' : 'Best guess';
      $('vName').textContent = name;
      $('vSub').textContent = sub + cut;
      $('vPct').textContent = matchText;
      $('vBar').style.width = pct(d.p);
      $('vAlts').textContent = alts.length ? (d.tier === 'body' ? 'Closest: ' : 'Or maybe: ') + alts.join(' · ') : '';
      $('cGrade').textContent = grade.name;
      $('cPips').querySelectorAll('i').forEach((p, i) => p.classList.toggle('on', i < 5 - cond.grade));
      $('cWhy').textContent = `${cond.says} · ${pct(r.cond[ci])}`;
      if (est) {
        $('range').textContent = `${money(est.low)} – ${money(est.high)} ${CURRENCY}${d.tier === 'exact' ? '' : ' · wide range, model unsure'}`;
        countUp(est.mid);
      } else {
        $('range').textContent = '';
        $('price').textContent = '$ —';
      }
    }
  }
  if (card.hidden) {
    card.hidden = false;
    app.classList.add('has-card');
  }
  layout();
}

// ---------- layout: fit the photo into whatever space the card leaves ----------
function layout(snap) {
  if (!shotSize) return;
  const W = innerWidth, H = innerHeight, narrow = W <= 760;
  let x0 = 12, y0 = 66, x1 = W - 12, y1 = H - 104;
  if (!card.hidden) {
    if (narrow) y1 = Math.max(y0 + 120, H - 98 - card.offsetHeight - 12); // card sits 98px above the bottom edge
    else x1 = W - 348 - 18 - 22;
  }
  const k = Math.min((x1 - x0) / shotSize.w, (y1 - y0) / shotSize.h);
  const w = shotSize.w * k, h = shotSize.h * k;
  frame.classList.toggle('snap', !!snap);
  Object.assign(frame.style, { left: x0 + (x1 - x0 - w) / 2 + 'px', top: y0 + (y1 - y0 - h) / 2 + 'px', width: w + 'px', height: h + 'px' });
}
addEventListener('resize', () => layout(true));

// ---------- buttons ----------
function syncButtons() {
  const live = app.classList.contains('live');
  const btn = $('scanBtn');
  $('flipBtn').hidden = !(live && matchMedia('(pointer: coarse)').matches);
  btn.disabled = broken || scanning || waiting;
  $('photoBtn').hidden = !live && !stream; // the big button already picks a photo then
  $('scanLbl').textContent = broken ? 'Unavailable' : live ? 'Scan' : scanning || waiting ? 'Scanning…' : stream ? 'Scan again' : shotSize ? 'New photo' : 'Choose photo';
}
$('scanBtn').onclick = () => {
  if (app.classList.contains('live')) { if (!grabVideo()) setStat('camera is still starting…'); }
  else if (stream) goLive();
  else $('file').click();
};
$('photoBtn').onclick = () => $('file').click();
$('gateGo').onclick = () => $('file').click();
$('flipBtn').onclick = async () => {
  facing = facing === 'environment' ? 'user' : 'environment';
  try { await startCamera(); } catch { setStat('could not switch camera'); }
};
$('file').onchange = () => { loadFile($('file').files[0]); $('file').value = ''; };

function enter() {
  if (!app.hidden) return;
  $('home').hidden = true;
  app.hidden = false;
  startWorker();
  syncButtons();
}
$('back').onclick = () => {
  stopCamera();
  clearScan();
  frame.hidden = true;
  app.classList.remove('live');
  $('gate').hidden = true;
  app.hidden = true;
  $('home').hidden = false;
};
$('goCam').onclick = openCamera;
$('goUpload').onclick = () => $('file').click();

// Drop or paste a picture anywhere.
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); loadFile(e.dataTransfer?.files?.[0]); });
addEventListener('paste', (e) => loadFile([...(e.clipboardData?.files || [])].find((f) => f.type.startsWith('image/'))));

if (DEMOS.length) {
  $('demos').hidden = false;
  for (const d of DEMOS) {
    const b = document.createElement('button');
    b.className = 'demo';
    b.title = d.credit || '';
    b.innerHTML = `<img src="${d.src}" alt="${d.label}" loading="lazy"><span>${d.label}</span>`;
    b.onclick = () => loadUrl(d.src);
    $('demoRow').append(b);
  }
}
