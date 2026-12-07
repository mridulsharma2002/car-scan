import { defineConfig } from 'vite';

// The ONNX runtime .wasm (~27 MB) is over Cloudflare's 25 MB asset limit, and
// Transformers.js loads it from the jsDelivr CDN at runtime anyway, so don't emit it.
const dropWasm = {
  name: 'drop-ort-wasm',
  generateBundle(_, bundle) {
    for (const k of Object.keys(bundle)) if (k.endsWith('.wasm')) delete bundle[k];
  },
};

export default defineConfig({
  plugins: [dropWasm],
  worker: { format: 'es', plugins: () => [dropWasm] },
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
  server: { host: true },
});
