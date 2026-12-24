import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { outline } from './track';
import type { ModelInfo, Race, RaceDetail, RaceSummary, Season, TrackData } from './types';

const read = <T>(name: string): T =>
  JSON.parse(readFileSync(join(process.cwd(), 'public', 'data', name), 'utf8')) as T;

export const races = read<RaceSummary[]>('races.json');
export const model = read<ModelInfo>('model.json');
export const seasons = [...new Set(races.map((r) => r.year))].sort((a, b) => b - a).map((y) => read<Season>(`seasons/${y}.json`));
export const readDetail = (slug: string) => read<RaceDetail>(`races/${slug}.detail.json`);
/** Null when nobody recorded the cars' positions for a race. */
export const readTrack = (slug: string): TrackData | null =>
  existsSync(join(process.cwd(), 'public', 'data', 'races', `${slug}.track.json`)) ? read<TrackData>(`races/${slug}.track.json`) : null;
export const readRace = (slug: string) => read<Race>(`races/${slug}.json`);

/** The latest season with enough races to judge by. Its model never saw it. */
export const testSeason = model.seasons.findLast((s) => s.races >= 15) ?? model.seasons[model.seasons.length - 1];

/** The replay on the home page: the latest race with predictions. */
export const featured = races.find((r) => r.scored)!;

/** Per race: the lap as an SVG path, and how many overtakes there were (null when unknown). */
export const tracks = new Map(races.flatMap((r) => {
  const t = readTrack(r.slug);
  return t ? [[r.slug, { path: outline(t, 80), passes: t.covered === undefined ? t.passes.length : null }] as const] : [];
}));
