import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sitemap from '@astrojs/sitemap';
import { defineConfig } from 'astro/config';

/** The pages read the race data once, at the start. While `npm run dev` runs, read it again when it changes. */
const freshData = {
  name: 'fresh-data',
  hooks: {
    'astro:server:setup': ({ server }) => {
      const folder = fileURLToPath(new URL('./public/data/', import.meta.url)).replaceAll('\\', '/');
      const reader = fileURLToPath(new URL('./src/lib/data.ts', import.meta.url));
      let timer;
      server.watcher.on('all', (_, file) => {
        if (!file.replaceAll('\\', '/').startsWith(folder)) return;
        clearTimeout(timer);
        timer = setTimeout(() => server.watcher.emit('change', reader), 1000); // once, after the last file
      });
    },
  },
};

/**
 * Browsers may only run the scripts this build made: files from this site, and inline scripts whose hash is
 * listed in the page. Styles may be inline, because team colours and chart sizes are style attributes.
 */
const contentSecurity = {
  name: 'content-security',
  hooks: {
    'astro:build:done': ({ dir }) => {
      const root = fileURLToPath(dir);
      for (const file of readdirSync(root, { recursive: true }).filter((f) => f.endsWith('.html'))) {
        const page = readFileSync(join(root, file), 'utf8');
        const inline = [...page.matchAll(/<script(?![^>]*(?:\ssrc=|application\/|type="speculationrules"))[^>]*>([\s\S]*?)<\/script>/g)];
        const hashes = new Set(inline.map(([, code]) => `'sha256-${createHash('sha256').update(code).digest('base64')}'`));
        const policy = [
          "default-src 'self'", `script-src 'self' ${[...hashes].join(' ')}`, "style-src 'self' 'unsafe-inline'", "img-src 'self' data:", "font-src 'self' data:",
          "object-src 'none'", "base-uri 'none'", "form-action 'none'",
        ].join('; ');
        writeFileSync(join(root, file), page.replace(/(<meta charset="utf-8"\s*\/?>)/i, `$1<meta http-equiv="Content-Security-Policy" content="${policy}">`));
      }
    },
  },
};

// The deploy workflow fills these in. Locally the site runs at the root.
export default defineConfig({
  site: process.env.SITE_URL || 'http://localhost:4321',
  base: process.env.BASE_PATH || '/',
  trailingSlash: 'always',
  // Pages load when you point at a link, so the transition starts at once.
  prefetch: { prefetchAll: true, defaultStrategy: 'hover' },
  integrations: [sitemap(), freshData, contentSecurity],
});
