import { races, tracks } from '../../lib/data';
import { place } from '../../lib/format';

/** Every race with its outline, for the drawer in the header. Loaded only when somebody opens it. */
export const GET = () =>
  new Response(JSON.stringify([...races].sort((a, b) => a.date.localeCompare(b.date))
    .map((r) => ({ slug: r.slug, year: r.year, name: place(r.event), path: tracks.get(r.slug)?.path ?? '' }))));
