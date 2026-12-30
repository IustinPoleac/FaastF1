import type { RaceSummary } from './types';

const base = import.meta.env.BASE_URL.replace(/\/$/, '');
export const url = (path: string) => `${base}/${path.replace(/^\//, '')}`;

export const longDate = (iso: string) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

/** "Austrian Grand Prix" becomes "Austrian GP": on its own, "Austrian" is not a name. */
export const gp = (event: string) => event.replace(/ Grand Prix.*$/, '\u00a0GP');

export const percent = (v: number) => `${Math.round(v * 100)}%`;

export const TYRE_NAMES: Record<string, string> = {
  S: 'soft', M: 'medium', H: 'hard', I: 'intermediate', W: 'wet', '?': 'unknown',
};

export const verdict = (r: RaceSummary) => {
  if (!r.scored) return r.tyreData ? 'No predictions' : 'Tyre data missing';
  return `${r.flagged} of ${r.scoredStops}`;
};

/** 87.335 becomes 1:27.335. */
export const lapTime = (s: number | null | undefined) => {
  if (s === null || s === undefined) return '';
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(3).padStart(6, '0')}`;
};

/** A true minus sign, so columns of gains and losses line up. */
export const signed = (v: number, digits = 0) => {
  const text = Math.abs(v).toFixed(digits);
  return Number(text) === 0 ? text : `${v > 0 ? '+' : '\u2212'}${text}`;
};

export const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export const median = (values: number[]) => {
  if (!values.length) return null;
  const v = [...values].sort((a, b) => a - b);
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};

const OUT: Record<string, string> = { R: 'Retired', D: 'Disqualified', N: 'Not classified', W: 'Did not start', F: 'Did not start', E: 'Excluded' };
export const placing = (classified: string) => (/^\d+$/.test(classified) ? classified : OUT[classified] ?? 'Out');
