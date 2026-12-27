import { defineConfig, devices } from '@playwright/test';

/** Runs against the finished build, the same files that get published. Base path included, because GitHub Pages has one. */
const base = 'http://localhost:4330/FaastF1/';
const browser = process.env.CHROMIUM ? { launchOptions: { executablePath: process.env.CHROMIUM } } : {};

export default defineConfig({
  testDir: 'tests',
  outputDir: 'test-results',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : 'list',
  use: { baseURL: base, trace: 'retain-on-failure', permissions: ['clipboard-read', 'clipboard-write'], ...browser },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1360, height: 900 } } },
    { name: 'phone', use: { ...devices['Pixel 7'] } },
  ],
  webServer: {
    command: 'npm run build && node tests/serve.mjs 4330',
    env: { SITE_URL: 'http://localhost:4330', BASE_PATH: '/FaastF1' },
    url: base,
    timeout: 180_000,
    reuseExistingServer: !process.env.CI,
  },
});
