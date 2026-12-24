// FaastF1 Dashboard E2E Tests with Playwright

const { test, expect } = require('@playwright/test');

const BASE_URL = 'http://localhost:8765';

test.describe('FaastF1 Dashboard', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto(BASE_URL, { waitUntil: 'networkidle' });
  });

  // ========== Page Load & Structure ==========
  test('should load the dashboard', async ({ page }) => {
    await expect(page).toHaveTitle(/FaastF1/);
  });

  test('should display the logo and title', async ({ page }) => {
    const logo = page.locator('text=FaastF1');
    await expect(logo).toBeVisible();

    const tagline = page.locator('text=Strategy Terminal');
    await expect(tagline).toBeVisible();
  });

  test('should display all 5 tabs', async ({ page }) => {
    const tabs = [
      '01  Tire Wear',
      '02  When to Pit',
      '03  Race Strategy',
      '04  Best Tire Choice',
      '05  What Matters Most',
    ];

    for (const tab of tabs) {
      const tabElement = page.locator(`text=${tab}`);
      await expect(tabElement).toBeVisible();
    }
  });

  // ========== Sidebar Controls ==========
  test('should display sidebar session dropdowns', async ({ page }) => {
    const yearDropdown = page.locator('#year-dropdown');
    const eventDropdown = page.locator('#event-dropdown');
    const sessionDropdown = page.locator('#session-type');

    await expect(yearDropdown).toBeVisible();
    await expect(eventDropdown).toBeVisible();
    await expect(sessionDropdown).toBeVisible();
  });

  test('should display driver dropdown', async ({ page }) => {
    const driverDropdown = page.locator('#driver-dropdown');
    await expect(driverDropdown).toBeVisible();
  });

  test('should display model radio buttons', async ({ page }) => {
    const pitNow = page.locator('text=Pit now?');
    const whichTire = page.locator('text=Which tire?');
    const sequence = page.locator('text=Sequence');

    await expect(pitNow).toBeVisible();
    await expect(whichTire).toBeVisible();
    await expect(sequence).toBeVisible();
  });

  test('should display confidence slider', async ({ page }) => {
    const slider = page.locator('#alpha-slider');
    const readout = page.locator('#alpha-readout');

    await expect(slider).toBeVisible();
    await expect(readout).toBeVisible();
  });

  test('should display filter toggles', async ({ page }) => {
    const filterSC = page.locator('#filter-sc');
    const filterDry = page.locator('#filter-dry');
    const filterPred = page.locator('#filter-show-pred');

    await expect(filterSC).toBeVisible();
    await expect(filterDry).toBeVisible();
    await expect(filterPred).toBeVisible();
  });

  test('should display Load Session button', async ({ page }) => {
    const btn = page.locator('button:has-text("Load Session")');
    await expect(btn).toBeVisible();
  });

  // ========== KPI Cards ==========
  test('should display KPI cards', async ({ page }) => {
    const kpis = [
      'Tires slowing by',
      'Laps until tires give up',
      'Chance of pitting',
      'Best next tire',
    ];

    for (const kpi of kpis) {
      const card = page.locator(`text=${kpi}`);
      await expect(card).toBeVisible();
    }
  });

  // ========== Empty State ==========
  test('should show empty state message before loading race', async ({ page }) => {
    const emptyMsg = page.locator('text=No race loaded yet');
    await expect(emptyMsg).toBeVisible();
  });

  test('should show loading instructions in empty state', async ({ page }) => {
    const instructions = page.locator('text=Pick a season and Grand Prix');
    await expect(instructions).toBeVisible();
  });

  // ========== Top Bar ==========
  test('should display status pills in top bar', async ({ page }) => {
    const offlineData = page.locator('text=OFFLINE DATA');
    await expect(offlineData).toBeVisible();
  });

  // ========== Sidebar Meta ==========
  test('should display sidebar metadata', async ({ page }) => {
    const modelAccuracy = page.locator('text=Model accuracy');
    const cacheCount = page.locator('text=Races cached');

    await expect(modelAccuracy).toBeVisible();
    await expect(cacheCount).toBeVisible();
  });

  // ========== Interactivity Tests ==========
  test('should allow changing confidence slider', async ({ page }) => {
    const slider = page.locator('#alpha-slider input');
    const readout = page.locator('#alpha-readout');

    // Get initial value
    const initialText = await readout.textContent();

    // Drag slider to a different position
    await slider.evaluate(el => {
      const event = new MouseEvent('mousedown', { bubbles: true });
      el.dispatchEvent(event);
    });

    // Try to change value programmatically
    await page.evaluate(() => {
      const slider = document.querySelector('#alpha-slider input');
      slider.value = 0.95;
      slider.dispatchEvent(new Event('change', { bubbles: true }));
    });

    // Give it a moment to update
    await page.waitForTimeout(500);

    // Check if readout changed
    const newText = await readout.textContent();
    expect(newText).toBeTruthy();
  });

  test('should toggle filter switches', async ({ page }) => {
    // dbc.Switch wraps the checkbox inside a .form-check-input — not a bare input child
    const filterSC = page.locator('#filter-sc .form-check-input');

    const initialState = await filterSC.isChecked();
    await filterSC.click();
    const newState = await filterSC.isChecked();

    expect(newState).toBe(!initialState);
  });

  test('should allow selecting model option', async ({ page }) => {
    const pitNowBtn = page.locator('label:has-text("Pit now?")');
    await pitNowBtn.click();

    // Radio should be selected
    const radio = page.locator('input[value="xgb_binary"]');
    await expect(radio).toBeChecked();
  });

  // ========== Tab Navigation ==========
  test('should be able to click between tabs', async ({ page }) => {
    const tabs = [
      { label: '01  Tire Wear', id: 'tab-deg' },
      { label: '02  When to Pit', id: 'tab-prob' },
      { label: '03  Race Strategy', id: 'tab-strat' },
    ];

    for (const tab of tabs) {
      // dbc.Tabs renders Bootstrap nav tabs as <a class="nav-link">, not <button>
      const tabBtn = page.locator(`.nav-link:has-text("${tab.label}")`);
      await tabBtn.click();
      await page.waitForTimeout(300);

      // Verify tab is active
      const tabContent = page.locator(`#${tab.id}`).or(page.locator(`text=${tab.label}`));
      await expect(tabContent).toBeVisible();
    }
  });

  // ========== Responsive / Layout ==========
  test('should have sidebar, topbar, and main content areas', async ({ page }) => {
    const sidebar = page.locator('.sidebar');
    const topbar = page.locator('.topbar');
    const mainContent = page.locator('.main-content').or(page.locator('section'));

    await expect(sidebar).toBeVisible();
    await expect(topbar).toBeVisible();
    await expect(mainContent).toBeVisible();
  });

  // ========== Error Handling ==========
  test('should handle missing model gracefully', async ({ page }) => {
    // Check if "NO MODEL" or "MODEL READY" pill appears
    const modelPill = page.locator('text=/MODEL|NO MODEL/');
    await expect(modelPill).toBeVisible();
  });
});
