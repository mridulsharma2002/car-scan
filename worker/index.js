// Tiny Worker in front of the static site. Its only job: pass model downloads through.
// Hugging Face refuses browser (CORS) requests from *.workers.dev pages, so the app asks
// for /hf/<model>/resolve/main/<file> on its own origin and this fetches it server-side.
const ALLOWED = /^\/hf\/Xenova\/(detr-resnet-50|slimsam-77-uniform|clip-vit-base-patch32)\/resolve\/main\//;

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (url.pathname.startsWith('/hf/')) {
      if (!ALLOWED.test(url.pathname) || req.method !== 'GET') return new Response('Not found', { status: 404 });
      const upstream = await fetch('https://huggingface.co/' + url.pathname.slice(4), {
        cf: { cacheEverything: true, cacheTtl: 7 * 86400 },
      });
      const headers = new Headers();
      for (const k of ['content-type', 'content-length', 'etag', 'last-modified']) {
        const v = upstream.headers.get(k);
        if (v) headers.set(k, v);
      }
      headers.set('cache-control', 'public, max-age=604800');
      return new Response(upstream.body, { status: upstream.status, headers });
    }
    return env.ASSETS.fetch(req);
  },
};
