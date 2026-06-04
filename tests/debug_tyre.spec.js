const { test, expect } = require('@playwright/test');
const BASE = 'http://localhost:8501';

test('debug: inspect DOM in TYRE DEG tab', async ({ page }) => {
  await page.goto(BASE);
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(5000);

  // Click TYRE DEG tab (index 2)
  const tabs = page.locator('button[role="tab"]');
  await tabs.nth(2).click();
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(5000);

  // Inspect DOM for plotly-related elements
  const domInfo = await page.evaluate(() => {
    const stPlotly = document.querySelectorAll('[data-testid="stPlotlyChart"]');
    const svgMain = document.querySelectorAll('svg.main-svg');
    const jsPlotly = document.querySelectorAll('.js-plotly-plot');
    const plotlyDiv = document.querySelectorAll('[class*="plotly"]');
    const allSvg = document.querySelectorAll('svg');
    const allDataTestIds = [...document.querySelectorAll('[data-testid]')].map(el => el.getAttribute('data-testid'));
    
    const svgMainInfo = [...svgMain].map(el => {
      const rect = el.getBoundingClientRect();
      return { class: el.className, width: rect.width, height: rect.height, visible: rect.width > 0 && rect.height > 0 };
    });

    return {
      stPlotlyCount: stPlotly.length,
      svgMainCount: svgMain.length,
      jsPlotlyCount: jsPlotly.length,
      plotlyDivCount: plotlyDiv.length,
      allSvgCount: allSvg.length,
      svgMainInfo,
      testIds: [...new Set(allDataTestIds)].sort(),
    };
  });
  
  console.log('DOM Info:', JSON.stringify(domInfo, null, 2));
  expect(true).toBe(true); // always pass, just for inspection
});
