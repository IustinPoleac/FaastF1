import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, test } from '@playwright/test';
import { lapTicks, niceTicks } from '../src/scripts/charts';
import { spotAt, spotsOf } from '../src/lib/track';

test.skip(({ viewport }) => (viewport?.width ?? 0) < 700, 'nothing here depends on the screen');
const DIST = join(import.meta.dirname, '..', 'dist');
const pages = () => readdirSync(DIST, { recursive: true, encoding: 'utf8' }).filter((f) => f.endsWith('.html'));

test('no link on any page is broken', () => {
  const broken = new Set<string>();
  for (const file of pages()) {
    const html = readFileSync(join(DIST, file), 'utf8');
    for (const [, target] of html.matchAll(/(?:href|src)="(\/[^"]*)"/g)) {
      const [path, id] = target.split('#');
      if (!path.startsWith('/FaastF1/')) { broken.add(`${file}: ${target} leaves the site's folder`); continue; }
      const local = join(DIST, path.slice('/FaastF1'.length), path.endsWith('/') ? 'index.html' : '');
      if (!existsSync(local)) broken.add(`${file}: ${target}`);
      else if (id && !readFileSync(local, 'utf8').includes(`id="${id}"`)) broken.add(`${file}: nothing called #${id}`);
    }
  }
  expect([...broken]).toEqual([]);
});

test('every race has a page, and every page a security policy', () => {
  const races: { slug: string }[] = JSON.parse(readFileSync(join(DIST, 'data', 'races.json'), 'utf8'));
  for (const { slug } of races) expect(existsSync(join(DIST, 'races', slug, 'index.html')), slug).toBe(true);
  for (const file of pages()) expect(readFileSync(join(DIST, file), 'utf8'), file).toContain('http-equiv="Content-Security-Policy"');
});

test('axis ticks are round and stay in range', () => {
  expect(lapTicks(71)).toEqual([1, 10, 20, 30, 40, 50, 60, 70]);
  expect(lapTicks(30)).toEqual([1, 5, 10, 15, 20, 25, 30]);
  expect(niceTicks(0, 2.6, 5)).toEqual([0, 1, 2]);
  for (const [low, top] of [[0, 1], [-3.2, 18], [80.4, 86.1]]) for (const v of niceTicks(low, top)) { expect(v).toBeGreaterThanOrEqual(low); expect(v).toBeLessThanOrEqual(top + 1e-6); }
});

test('a pass belongs to the corner it leads into, also across the finish line', () => {
  const track = { length: 5000, corners: [['1', 600], ['2', 2000], ['3', 4000]], track: [], passes: [], rotation: 0, skipped: {} } as never;
  const spots = spotsOf(track);
  const place = (at: number) => spots[spotAt(spots, at)].name;
  expect(place(500)).toBe('Turn 1');
  expect(place(640)).toBe('Turn 1');
  expect(place(1500)).toBe('Turn 2');
  expect(place(4900)).toBe('Turn 1');
});
