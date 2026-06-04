// @ts-check
const { defineConfig, devices } = require('@playwright/test');

module.exports = defineConfig({
  testDir: './tests',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  retries: 1,
  workers: 1,
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'tests/report' }]],

  use: {
    baseURL: 'http://localhost:8501',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
    actionTimeout: 15_000,
    navigationTimeout: 30_000,
  },

  projects: [
    {
      name: 'streamlit-chromium',
      testMatch: 'streamlit.spec.js',
      use: { ...devices['Desktop Chrome'] },
    },
    {
      name: 'dash-chromium',
      testMatch: 'e2e.spec.js',
      use: { ...devices['Desktop Chrome'], baseURL: 'http://localhost:8765' },
    },
  ],
});
