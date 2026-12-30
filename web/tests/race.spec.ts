import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';

const RACE = 'races/2026-austrian/';
const open = async (page: Page, path = RACE) => {
  await page.goto(path);
  await expect(page.locator('race-replay .rows button').first()).toBeVisible();
};
const shown = (page: Page) => page.locator('.parts section[id]:not([hidden])').evaluateAll((all) => all.map((s) => s.id));
const slide = (page: Page, lap: number) => page.locator('race-replay input[type=range]').first().evaluate((el: HTMLInputElement, v) => {
  el.value = String(v);
  el.dispatchEvent(new Event('input', { bubbles: true }));
}, lap);

test.describe('replay', () => {
  test('shows the running order and the calls of the data file', async ({ page }) => {
    await open(page);
    const race = await (await page.request.get('data/races/2026-austrian.json')).json();
    for (const lap of [1, 19, 45, race.laps]) {
      await slide(page, lap);
      await expect(page.locator('.lapcount')).toHaveText(`Lap ${lap} of ${race.laps}`);
      const cars = race.drivers.flatMap((d: any) => { const i = d.lap.indexOf(lap); return i < 0 ? [] : [{ code: d.code, pos: d.pos[i], c: d.chance[i], stop: d.stops.includes(lap) }]; });
      cars.sort((a: any, b: any) => a.pos - b.pos);
      const rows = page.locator('race-replay .rows li');
      expect((await rows.locator('.code').allTextContents()).slice(0, cars.length)).toEqual(cars.map((c: any) => c.code));
      const level = cars.map((c: any) => (c.stop || c.c === null ? 'quiet' : c.c >= 50 ? 'call' : c.c >= 25 ? 'likely' : ''));
      expect((await rows.locator('.chance').evaluateAll((all) => all.map((e) => e.className.replace('chance', '').trim()))).slice(0, cars.length)).toEqual(level);
    }
  });

  test('plays, pauses, and stops when you go elsewhere', async ({ page }) => {
    await open(page);
    await page.getByRole('button', { name: 'Play' }).click();
    await expect(page.locator('.lapcount')).toHaveText('Lap 12 of 71', { timeout: 5000 });
    await page.getByRole('link', { name: 'Result', exact: true }).click();
    await page.getByRole('link', { name: 'Replay', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible();
  });

  test('a copied link opens the same lap and driver', async ({ page }) => {
    // Safari never lets a test read the clipboard, so listen to what is written to it.
    await page.addInitScript(() => {
      const write = navigator.clipboard.writeText.bind(navigator.clipboard);
      navigator.clipboard.writeText = (text) => { Object.assign(window, { copied: text }); return write(text); };
    });
    await open(page);
    await slide(page, 21);
    await page.locator('race-replay .rows button', { hasText: 'VER' }).click();
    await page.getByRole('button', { name: 'Copy link to this lap' }).click();
    await expect(page.getByRole('button', { name: 'Link copied' })).toBeVisible();
    const link = await page.evaluate(() => (window as unknown as { copied: string }).copied);
    expect(link).toMatch(/\/FaastF1\/races\/2026-austrian\/\?lap=21&driver=VER$/);
    await open(page, link);
    await expect(page.locator('.lapcount')).toHaveText('Lap 21 of 71');
    await expect(page.locator('.b-code')).toHaveText('VER');
    await expect(page.locator('race-bar select')).toHaveValue('VER');
  });

  test('a broken link still opens the race', async ({ page }) => {
    await open(page, `${RACE}?lap=999&driver=<b>nobody</b>`);
    await expect(page.locator('.lapcount')).toHaveText('Lap 71 of 71');
    await open(page, `${RACE}?lap=abc`);
    await expect(page.locator('.lapcount')).toHaveText('Lap 10 of 71');
  });

  test('says so when the data cannot be loaded', async ({ page }) => {
    await page.route('**/2026-austrian.json', (r) => r.abort());
    await page.goto(RACE);
    await expect(page.locator('race-replay .loading')).toContainText('did not load');
  });
});

test.describe('parts of the page', () => {
  test('one at a time, with working back and forward', async ({ page }) => {
    await open(page);
    expect(await shown(page)).toEqual(['replay']);
    for (const link of await page.locator('race-bar nav a').all()) {
      await link.click();
      expect(await shown(page)).toEqual([(await link.getAttribute('href'))!.slice(1)]);
      await expect(link).toHaveAttribute('aria-current', 'true');
    }
    await page.goBack();
    expect(await shown(page)).toEqual(['compare']);
    await page.goForward();
    expect(await shown(page)).toEqual(['qualifying']);
    await expect(page.locator('.then')).toBeHidden();
  });

  test('a link to a part opens it, and the button leads to the next', async ({ page }) => {
    await page.goto(`${RACE}#pace`);
    await expect(page.getByRole('heading', { name: 'Pace', exact: true })).toBeVisible();
    await page.getByRole('link', { name: 'Next: tyre wear' }).click();
    await expect(page.getByRole('heading', { name: 'Tyre wear', exact: true })).toBeInViewport();
    expect(await shown(page)).toEqual(['tyres']);
  });

  test('a link to a part shows its heading below the bar', async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    for (const id of ['result', 'overtakes', 'qualifying']) {
      await page.goto('glossary/');
      await page.goto(`${RACE}#${id}`);
      await expect(page.locator('race-bar[data-docked]')).toBeVisible();
      await expect.poll(() => page.evaluate((part) => document.querySelector(`#${part} h2`)!.getBoundingClientRect().top - document.querySelector('race-bar')!.getBoundingClientRect().bottom, id), id).toBeGreaterThan(8);
    }
  });

  test('opens the part in which the browser finds a word', async ({ page }) => {
    await open(page);
    await page.locator('#qualifying h2').evaluate((el) => el.dispatchEvent(new Event('beforematch', { bubbles: true })));
    expect(await shown(page)).toEqual(['qualifying']);
  });

  test('every chart is drawn and every part passes the accessibility check', async ({ page }) => {
    test.slow();
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await open(page);
    for (const link of await page.locator('race-bar nav a').all()) {
      await link.click();
      const part = page.locator((await link.getAttribute('href'))!);
      for (const chart of await part.locator('[data-chart]').all()) {
        await chart.scrollIntoViewIfNeeded();
        await expect(chart).toHaveAttribute('data-seen', '');
        expect(await chart.locator('path').count()).toBeGreaterThan(0);
      }
      const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']).analyze();
      expect(violations.map((v) => `${v.id}: ${v.nodes[0].target}`), (await link.textContent())!).toEqual([]);
    }
  });

  test('a label goes away when you do something else', async ({ page, isMobile }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' }); // charts are there at once instead of drawing themselves
    await page.goto(`${RACE}#pace`);
    const chart = page.locator('[data-chart=pace]');
    await expect(chart).toHaveAttribute('data-seen', '');
    const label = page.locator('.tip');
    const point = async (host = chart) => {
      await host.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForTimeout(100); // that scroll has to be over, because scrolling hides the label
      const box = (await host.boundingBox())!;
      const at = [box.x + box.width / 2, box.y + 60] as const;
      if (!isMobile) await page.mouse.move(at[0] - 40, at[1]);
      if (isMobile) await page.touchscreen.tap(...at); else await page.mouse.move(...at);
      await expect(label).toBeVisible();
    };
    await point();
    await page.waitForTimeout(400);
    await expect(label, 'time to read it after a tap').toBeVisible();
    await page.evaluate(() => scrollBy({ top: 150, behavior: 'instant' }));
    await page.waitForTimeout(500); // Safari reports a mouse that is not there a moment after scrolling
    await expect(label).toBeHidden();

    await point();
    if (isMobile) await page.getByRole('heading', { name: 'Pace', exact: true }).tap(); else await page.mouse.move(5, 5);
    await expect(label).toBeHidden();

    await point();
    await page.keyboard.press('Escape');
    await expect(label).toBeHidden();

    await page.getByRole('link', { name: 'Positions', exact: true }).click();
    await point(page.locator('[data-chart=positions]'));
    if (!isMobile) await expect(page.locator('[data-chart=positions] .near')).toHaveCount(1); // a tap redraws the chart for that driver
    await page.getByRole('link', { name: 'Compare', exact: true }).click();
    await expect(label).toBeHidden();
    await expect(page.locator('.near')).toHaveCount(0);
  });

  test('one driver is followed everywhere', async ({ page }) => {
    await open(page);
    await page.locator('race-bar select').selectOption('LEC');
    await expect(page.locator('.b-code')).toHaveText('LEC');
    await page.getByRole('link', { name: 'Strategy', exact: true }).click();
    await expect(page.locator('[data-chart=chance] [data-id=LEC]')).toHaveAttribute('aria-pressed', 'true');
    await page.locator('[data-chart=chance] [data-id=ALO]').click();
    await expect(page.locator('race-bar select')).toHaveValue('ALO');
    await page.getByRole('link', { name: 'Compare', exact: true }).click();
    await expect(page.locator('.who-a')).toHaveText('Fernando Alonso');
    await expect(page.locator('.who-b')).toHaveText('Lance Stroll');
  });

  test('overtakes are listed by corner and by driver', async ({ page }) => {
    await page.goto(`${RACE}#overtakes`);
    await expect(page.locator('race-track[data-ready]')).toBeVisible();
    await expect(page.locator('.t-count')).toContainText('62');
    const spot = page.locator('.spots button').first();
    const bar = (await spot.locator('.kept').boundingBox())!;
    expect(bar.height, 'the bars can be seen').toBeGreaterThan(8);
    expect(bar.width).toBeGreaterThan(20);
    await spot.click();
    await expect(spot).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('.passes li')).toHaveCount(Number(await spot.locator('b').textContent()));
  });
});

test('without JavaScript every part can be read', async ({ browser }) => {
  const page = await browser.newPage({ javaScriptEnabled: false });
  await page.goto(`http://localhost:4330/FaastF1/${RACE}`);
  for (const name of ['Result', 'Strategy', 'Pace', 'Qualifying']) await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
  await expect(page.locator('#result tbody tr')).toHaveCount(22);
  await page.close();
});

test('on paper every part and every chart is there, in the light theme', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await open(page);
  await expect(page.locator('race-lab')).toHaveAttribute('data-ready', '');
  await page.emulateMedia({ media: 'print', colorScheme: 'dark' });
  for (const id of ['result', 'strategy', 'pace', 'tyres', 'positions', 'compare', 'qualifying']) await expect(page.locator(`#${id} h2`)).toBeVisible();
  const clipped = await page.locator('[data-chart]').evaluateAll((all) => all.filter((c) => getComputedStyle(c).clipPath !== 'none').length);
  expect(clipped).toBe(0);
  expect(await page.evaluate(() => getComputedStyle(document.body).color)).toBe('rgb(14, 34, 54)');
  await expect(page.locator('race-bar')).toBeHidden();
});
