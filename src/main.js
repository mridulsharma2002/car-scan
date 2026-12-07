import '@fontsource/barlow/latin-400.css';
import '@fontsource/barlow/latin-500.css';
import '@fontsource/barlow/latin-600.css';
import '@fontsource/barlow-condensed/latin-800-italic.css';
import '@fontsource/barlow-condensed/latin-900-italic.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/ibm-plex-mono/latin-500.css';
import './style.css';
import { CARS, CONDITIONS, GRADES, CURRENCY, carName, estimate, money } from './catalog.js';
import { DEMOS } from './demos.js';

const $ = (id) => document.getElementById(id);
const app = $('app'), video = $('vid'), frame = $('frame');
const shot = $('shot'), fx = $('fx'), blur = $('blur'), card = $('card');
const MAX_SIDE = 960; // photos are shrunk to this before the AI sees them
const PINK = '#ff3d9a', PURPLE = '#8a4dff', ORANGE = '#ff9a3d';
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
  worker.onerror = (e) => fail(e.message || 'The worker script failed to load.');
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
      segName = m.segmenter === 'yolo' ? 'YOLO' : 'DETR';
      $('load').hidden = true;
      setStat(`ready · ${segName} + CLIP on your device`);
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
  worker.postMessage({ type: 'load' });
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
  showCard();
}
function onCar(m) {
  const c = cars[m.index];
  if (!c) return;
  c.result = m;
  if (m.index === sel) showCard();
}
function onDone(m) {
  scanning = false;
  if (m.count) setStat(`${m.count} vehicle${m.count === 1 ? '' : 's'} · ${(m.ms / 1000).toFixed(1)} s · ${segName} + CLIP`);
  syncButtons();
}
function onFail(m) {
  scanning = false;
  setStat('scan failed: ' + m.message);
  if (!cars.length) { cars = []; showCard('Scan failed', 'Something went wrong while scanning. Try another photo.'); }
  syncButtons();
}

// ---------- the glowing mask ----------
// From the AI's yes/no mask we build three small pictures per car, once:
// a tinted fill, a thin outline, and the plain mask (used to clip the moving scan line).
function layers(mask, box, w, h) {
  const mk = () => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
  const alpha = mk(), edge = mk();
  const a = new ImageData(w, h), e = new ImageData(w, h);
  const on = (x, y) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] > 0;
  const rim = new Uint8Array(w * h);
  for (let y = box[1]; y <= box[3]; y++) {
    for (let x = box[0]; x <= box[2]; x++) {
      if (!mask[y * w + x]) continue;
      const i = (y * w + x) * 4;
      a.data[i] = a.data[i + 1] = a.data[i + 2] = a.data[i + 3] = 255;
      if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) rim[y * w + x] = 1;
    }
  }
  // Thicken the one-pixel rim a little so it survives being scaled to the screen.
  const T = w > 700 ? 2 : 1;
  for (let y = Math.max(0, box[1] - T); y <= Math.min(h - 1, box[3] + T); y++) {
    for (let x = Math.max(0, box[0] - T); x <= Math.min(w - 1, box[2] + T); x++) {
      let hit = false;
      for (let dy = -T; dy <= T && !hit; dy++) {
        for (let dx = -T; dx <= T; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h && rim[yy * w + xx]) { hit = true; break; }
        }
      }
      if (hit) { const i = (y * w + x) * 4; e.data[i] = e.data[i + 1] = e.data[i + 2] = e.data[i + 3] = 255; }
    }
  }
  alpha.getContext('2d').putImageData(a, 0, 0);
  edge.getContext('2d').putImageData(e, 0, 0);
  const tint = (from, to) => {
    const c = mk(), g = c.getContext('2d');
    const gr = g.createLinearGradient(box[0], box[1], box[2], box[3]);
    gr.addColorStop(0, from);
    gr.addColorStop(1, to);
    g.fillStyle = gr;
    g.fillRect(0, 0, w, h);
    // Fine diagonal hatching, like a targeting overlay.
    g.globalAlpha = 0.35;
    g.strokeStyle = '#fff';
    g.lineWidth = 1;
    g.beginPath();
    for (let d = -h; d < w; d += 9) { g.moveTo(d, 0); g.lineTo(d + h, h); }
    g.stroke();
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(alpha, 0, 0);
    return c;
  };
  return { alpha, edge, fillSel: tint(PINK, ORANGE), fillDim: tint(PURPLE, PURPLE) };
}

const tmp = document.createElement('canvas');
function drawFx(t) {
  requestAnimationFrame(drawFx);
  if (frame.hidden || !shotSize) return;
  const { w, h } = shotSize;
  const g = fx.getContext('2d');
  g.clearRect(0, 0, w, h);
  const pulse = calm ? 0.5 : 0.5 + 0.5 * Math.sin(t / 380);
  cars.forEach((c, i) => {
    const on = i === sel;
    g.globalCompositeOperation = 'source-over';
    g.shadowBlur = 0;
    g.globalAlpha = on ? 0.3 + 0.12 * pulse : 0.2;
    g.drawImage(on ? c.fillSel : c.fillDim, 0, 0);
    if (!c.result && scanning && !calm) {
      // A bright line sweeping down the car while CLIP is thinking.
      if (tmp.width !== w || tmp.height !== h) { tmp.width = w; tmp.height = h; }
      const q = tmp.getContext('2d');
      const bh = c.box[3] - c.box[1], band = Math.max(14, bh * 0.16);
      const y = c.box[1] - band + ((t / 1100) % 1) * (bh + band);
      q.globalCompositeOperation = 'source-over';
      q.clearRect(0, 0, w, h);
      const gr = q.createLinearGradient(0, y, 0, y + band);
      gr.addColorStop(0, 'rgba(255,255,255,0)');
      gr.addColorStop(1, 'rgba(255,255,255,.85)');
      q.fillStyle = gr;
      q.fillRect(c.box[0], y, c.box[2] - c.box[0] + 1, band);
      q.globalCompositeOperation = 'destination-in';
      q.drawImage(c.alpha, 0, 0);
      g.globalAlpha = 1;
      g.globalCompositeOperation = 'lighter';
      g.drawImage(tmp, 0, 0);
      g.globalCompositeOperation = 'source-over';
    }
    g.globalAlpha = on ? 1 : 0.75;
    g.shadowColor = on ? PINK : PURPLE;
    g.shadowBlur = (on ? 12 + 10 * pulse : 8) * (w / 640);
    g.drawImage(c.edge, 0, 0);
    g.drawImage(c.edge, 0, 0);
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
    const top = r.guesses[0], car = CARS[top.i];
    const unsure = top.p < 0.3;
    card.classList.toggle('warn', unsure);
    $('cardTag').textContent = unsure ? 'Best guess' : 'Vehicle scanned';
    $('vName').textContent = carName(car);
    const [y0, y1] = r.years;
    $('vSub').textContent = `${y0 === y1 ? y0 : `${y0}–${y1}`} · ${car.kind}`;
    $('vPct').textContent = 'match ' + pct(top.p);
    $('vBar').style.width = pct(top.p);
    const alts = r.guesses.slice(1).filter((g) => g.p >= 0.03).map((g) => `${carName(CARS[g.i])} ${pct(g.p)}`);
    $('vAlts').textContent = alts.length ? 'Or maybe: ' + alts.join(' · ') : '';
    const ci = r.cond.indexOf(Math.max(...r.cond));
    const cond = CONDITIONS[ci], grade = GRADES[cond.grade];
    $('cGrade').textContent = grade.name;
    $('cPips').querySelectorAll('i').forEach((p, i) => p.classList.toggle('on', i < 5 - cond.grade));
    $('cWhy').textContent = `${cond.says} · ${pct(r.cond[ci])}`;
    const est = estimate(car, r.years, cond.grade);
    $('range').textContent = `${money(est.low)} – ${money(est.high)} ${CURRENCY}`;
    countUp(est.mid);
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
