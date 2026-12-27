import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

/** One of every kind of page: dry, wet, no predictions, no tyre data, and a race that was never raced. */
const PAGES = [
  '', 'races/', 'seasons/', 'seasons/2026/', 'how-it-works/', 'glossary/', '404.html',
  'races/2026-austrian/', 'races/2026-bahrain/', 'races/2021-monaco/', 'races/2022-austrian/', 'races/2021-belgian/',
];

for (const path of PAGES) {
  test(`/${path} works in both themes`, async ({ page }) => {
    const problems: string[] = [];
    page.on('console', (m) => { if (m.type() === 'error') problems.push(m.text()); });
    page.on('pageerror', (e) => problems.push(e.message));
    page.on('response', (r) => { if (r.status() >= 400) problems.push(`${r.status()} ${r.url()}`); });

    for (const colorScheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.goto(path, { waitUntil: 'networkidle' });
      await expect(page.locator('h1')).toHaveCount(1);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      expect(overflow, 'the page must not scroll sideways').toBeLessThanOrEqual(0);
      const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze();
      expect(violations.map((v) => `${v.id}: ${v.nodes[0].target}`), colorScheme).toEqual([]);
    }
    expect(problems).toEqual([]);
  });
}

test('every page tells search engines and browsers what it is', async ({ page }) => {
  for (const path of PAGES.filter((p) => p !== '404.html')) {
    await page.goto(path);
    expect((await page.title()).length, path).toBeGreaterThan(10);
    await expect(page.locator('meta[name=description]')).toHaveAttribute('content', /.{30,}/);
    await expect(page.locator('meta[property="og:image"]')).toHaveAttribute('content', /^http.*share\.png$/);
    await expect(page.locator('link[rel=canonical]')).toHaveAttribute('href', /\/$|\.html$/);
  }
});

test('scripts that are not part of the build do not run', async ({ page }) => {
  await page.goto('');
  const ran = await page.evaluate(() => {
    const script = document.createElement('script');
    script.textContent = 'window.injected = true';
    document.body.append(script);
    return 'injected' in window;
  });
  expect(ran).toBe(false);
});

test('theme button switches and is remembered', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' });
  await page.goto('');
  const sheet = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const light = await sheet();
  await page.getByRole('button', { name: 'Use the dark theme' }).click();
  const dark = await sheet();
  expect(dark).not.toBe(light);
  await page.goto('races/');
  expect(await sheet()).toBe(dark);
  await page.getByRole('button', { name: 'Use the light theme' }).click();
  expect(await sheet()).toBe(light);
});

test('race menu opens with the keyboard and leads to a race', async ({ page }) => {
  await page.goto('');
  const menu = page.getByRole('button', { name: 'Races', exact: true });
  await menu.focus();
  await page.keyboard.press('Enter');
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  await page.getByRole('group', { name: 'Season' }).getByRole('button', { name: '2021' }).click();
  await expect(page.locator('.drawer-tracks a')).toHaveCount(22);
  await page.keyboard.press('Escape');
  await expect(menu).toHaveAttribute('aria-expanded', 'false');
  await expect(menu).toBeFocused();
  await page.keyboard.press('Enter');
  await page.getByRole('group', { name: 'Season' }).getByRole('button', { name: '2021' }).click();
  await page.locator('.drawer-tracks').getByRole('link', { name: 'Monaco' }).click();
  await expect(page).toHaveURL(/races\/2021-monaco\/$/);
});

test('older seasons are folded, and a link to one opens it', async ({ page }) => {
  await page.goto('races/');
  await expect(page.locator('details[open]')).toHaveCount(1);
  await page.getByRole('link', { name: '2023', exact: true }).click();
  await expect(page.locator('#y2023')).toHaveAttribute('open', '');
  await expect(page.locator('#y2023').getByRole('link').first()).toBeVisible();
});

test('season page follows the driver you pick', async ({ page }) => {
  await page.goto('seasons/2026/');
  await page.locator('.follow select').selectOption('HAM');
  await expect(page.locator('tr[data-code=HAM][data-picked]').first()).toBeVisible();
  await expect(page.locator('[data-chart=points] .strong')).toHaveText('HAM');
});
