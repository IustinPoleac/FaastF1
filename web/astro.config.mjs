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

// The deploy workflow fills these in. Locally the site runs at the root.
export default defineConfig({
  site: process.env.SITE_URL || 'http://localhost:4321',
  base: process.env.BASE_PATH || '/',
  trailingSlash: 'always',
  // Pages load when you point at a link, so the transition starts at once.
  prefetch: { prefetchAll: true, defaultStrategy: 'hover' },
  integrations: [sitemap(), freshData],
});
