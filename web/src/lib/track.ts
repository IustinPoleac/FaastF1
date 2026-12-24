import type { TrackData } from './types';

/** Corners closer together than this read as one place, such as a chicane. */
const JOIN_M = 160;
/** But a run of bends is split once it gets this long. */
const PLACE_M = 500;

export interface Spot { name: string; short: string; at: number; end: number }

/** Places on the lap that overtakes are counted at: corners, or stretches where nobody numbers them. */
export const spotsOf = (t: Pick<TrackData, 'corners' | 'length'>): Spot[] => {
  if (!t.corners.length) {
    const n = Math.max(6, Math.round(t.length / 600));
    return Array.from({ length: n }, (_, i) => {
      const at = ((i + 0.5) * t.length) / n, km = (Math.round(at / 100) / 10).toFixed(1);
      return { name: `Around ${km} km`, short: `${km} km`, at, end: ((i + 1) * t.length) / n - 50 };
    });
  }
  const groups: { first: string; last: string; at: number; end: number }[] = [];
  for (const [n, at] of [...t.corners].sort((a, b) => a[1] - b[1])) {
    const g = groups[groups.length - 1];
    if (g && at - g.end < JOIN_M && at - g.at < PLACE_M) { g.last = n; g.end = at; } else groups.push({ first: n, last: n, at, end: at });
  }
  return groups.map(({ first, last, at, end }) => {
    const range = first === last ? first : `${first}\u2013${last}`;
    return { name: `Turn${first === last ? '' : 's'} ${range}`, short: `T${range}`, at, end };
  });
};

/** A pass belongs to the corner it leads into; just after the apex still counts. */
export const spotAt = (spots: Spot[], metres: number) => {
  const i = spots.findIndex((s) => metres <= s.end + 50);
  return i < 0 ? 0 : i;
};

const REASONS: [keyof TrackData['skipped'], string][] = [
  ['start', 'on the opening lap'], ['pits', 'in the pits'], ['neutral', 'behind a safety car or around a restart'],
  ['slow', 'past a slow or broken-down car'], ['swaps', 'swapped back within seconds'], ['unclear', 'that the position data could not confirm'],
];
const list = new Intl.ListFormat('en', { type: 'conjunction' });
export const leftOut = (skipped: TrackData['skipped']) =>
  list.format(REASONS.filter(([k]) => skipped[k]).map(([k, text]) => `${skipped[k]} ${text}`));

/** The lap as an SVG path in a box 100 wide and 75 high, the way maps usually show it: a smooth curve through the points. */
export const outline = (t: Pick<TrackData, 'track' | 'rotation'>, points = 120) => {
  const r = (t.rotation * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r);
  const step = t.track.length / points;
  const p = Array.from({ length: points }, (_, i) => t.track[Math.floor(i * step)]).map(([x, y]) => [x * c - y * s, -(x * s + y * c)]);
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const k = Math.min(94 / (x1 - x0), 69 / (y1 - y0));
  // In tenths, relative to the point before: half the size of absolute coordinates.
  const q = p.map(([x, y]) => [Math.round((x - (x0 + x1) / 2) * k * 10 + 500), Math.round((y - (y0 + y1) / 2) * k * 10 + 375)]);
  const at = (i: number) => q[(i + points) % points];
  const n = (v: number) => String(Math.round(v) / 10).replace(/^(-?)0\./, '$1.');
  const curve = q.map((a, i) => {
    const [before, b, after] = [at(i - 1), at(i + 1), at(i + 2)];
    return [0, 1].map((d) => [(b[d] - before[d]) / 6, b[d] - a[d] - (after[d] - a[d]) / 6, b[d] - a[d]]);
  }).map(([x, y]) => `c${[x[0], y[0], x[1], y[1], x[2], y[2]].map(n).join(' ')}`);
  return `M${n(q[0][0])} ${n(q[0][1])}${curve.join('')}Z`;
};
