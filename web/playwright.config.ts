import { defineConfig, devices } from '@playwright/test';

/** Runs against the finished build, the same files that get published. Base path included, because GitHub Pages has one. */
const base = 'http://localhost:4330/FaastF1/';
const chromium = {
  permissions: ['clipboard-write'],
  ...(process.env.CHROMIUM ? { launchOptions: { executablePath: process.env.CHROMIUM } } : {}),
};

export default defineConfig({
  testDir: 'tests',
  outputDir: 'test-results',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : 'list',
  use: { baseURL: base, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1360, height: 900 }, ...chromium } },
    { name: 'phone', use: { ...devices['Pixel 7'], ...chromium } },
    { name: 'iphone', use: { ...devices['iPhone 15'] } },  // Safari's engine, which handles touch its own way
  ],
  webServer: {
    command: 'npm run build && node tests/serve.mjs 4330',
    env: { SITE_URL: 'http://localhost:4330', BASE_PATH: '/FaastF1' },
    url: base,
    timeout: 180_000,
    reuseExistingServer: !process.env.CI,
  },
});
