// @ts-check
import { defineConfig } from 'astro/config';

// SITE_URL and BASE_PATH are optional, for serving under a sub-path (the Pages workflow sets them from the
// repository's Pages settings). SITE_URL also makes the preview-image address absolute, which link previews require.
// Math is rendered by src/lib/math.ts (KaTeX at build time).
export default defineConfig({
  site: process.env.SITE_URL,
  base: process.env.BASE_PATH ?? '/',
  build: { inlineStylesheets: 'auto' },
});
