// Build step: work out CLIP's text vectors for every sentence the app compares photos against,
// and save them as public/clip-text.bin. Then a phone never has to download the 67 MB text model
// or spend minutes running it. Runs before `vite build` (see package.json). If it fails (no
// network, say), the build carries on and the app falls back to doing it in the browser.
import { writeFileSync, mkdirSync } from 'node:fs';
import { AutoTokenizer, CLIPTextModelWithProjection } from '@huggingface/transformers';
import { textTargets } from '../src/catalog.js';

const MODEL = 'Xenova/clip-vit-base-patch32';
const D = 512;
const OUT = new URL('../public/clip-text.bin', import.meta.url);

const unit = (v) => {
  let s = 0;
  for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / s);
};

try {
  const t0 = Date.now();
  const targets = textTargets();
  const sentences = targets.flat();
  // Same quantized model the browser uses, so the vectors match what it would compute.
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  const model = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' });
  const embs = [];
  for (let i = 0; i < sentences.length; i += 32) {
    const inputs = tokenizer(sentences.slice(i, i + 32), { padding: true, truncation: true });
    const { text_embeds } = await model(inputs);
    for (let r = 0; r < text_embeds.dims[0]; r++) embs.push(unit(text_embeds.data.slice(r * D, (r + 1) * D)));
  }
  const flat = new Float32Array(targets.length * D);
  let k = 0;
  targets.forEach((t, i) => {
    const avg = new Float32Array(D);
    for (let j = 0; j < t.length; j++, k++) for (let d = 0; d < D; d++) avg[d] += embs[k][d];
    flat.set(unit(avg), i * D);
  });
  mkdirSync(new URL('../public/', import.meta.url), { recursive: true });
  writeFileSync(OUT, Buffer.from(flat.buffer));
  console.log(`embed-text: ${targets.length} targets from ${sentences.length} sentences, ${(flat.byteLength / 1e6).toFixed(2)} MB, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
} catch (err) {
  console.warn('embed-text: skipped, the app will compute these in the browser instead:', err?.message || err);
}
