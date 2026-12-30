import type { Season } from '../lib/types';
import { count } from '../lib/format';
import { niceTicks } from '../lib/ticks';
import { GREY, Plot } from './charts';

class SeasonPoints extends HTMLElement {
  connectedCallback() {
    const host = this.querySelector<HTMLElement>('[data-chart="points"]');
    const select = document.querySelector<HTMLSelectElement>('.follow select');
    const source = document.getElementById('season-data');
    if (host && select && source) this.start(host, select, source);
  }

  private start(host: HTMLElement, select: HTMLSelectElement, source: HTMLElement) {
    const season = JSON.parse(source.textContent!) as Pick<Season, 'rounds' | 'drivers'>;
    const plot = new Plot(host);
    const lines = season.drivers.map((d) => {
      let sum = 0;
      return { d, points: d.perRace.map((p, i) => [i + 1, (sum += p)] as [number, number]) };
    });
    // One race makes no line yet, so the first one starts at zero points.
    const opening = season.rounds.length === 1;
    if (opening) for (const l of lines) l.points.unshift([0, 0]);
    const top = Math.max(...season.drivers.map((d) => d.points), 1);
    const draw = () => {
      const picked = select.value;
      const ordered = [...lines].sort((a, b) => Number(a.d.code === picked) - Number(b.d.code === picked));
      plot.draw({
        name: `Championship points by race. ${season.drivers.slice(0, 3).map((d) => `${d.name} ${d.points}`).join(', ')}.`,
        lines: ordered.map(({ d, points }) => {
          const mine = d.code === picked;
          const rank = season.drivers.indexOf(d);
          return { id: d.code, points, color: mine ? 'var(--ink)' : GREY, width: mine ? 4 : 1.75, ...(mine || rank < 8 ? { label: d.code } : {}) };
        }),
        height: 420, x: [opening ? 0 : 1, season.rounds.length], y: [0, top], zero: true,
        xTicks: season.rounds.map((_, i) => i + 1).filter((n) => n === 1 || n % (innerWidth < 640 ? 5 : 2) === 0),
        yTicks: niceTicks(0, top, 5), xTitle: 'Race of the season', yTitle: 'Points, sprints included',
        tip: (line, n, v) => `${lines.find((l) => l.d.code === line.id)!.d.name}: ${count(v, 'point')} ${n ? `after ${season.rounds[n - 1].name}` : 'before the season'}`,
        pick: (id) => { select.value = id; draw(); },
      });
      for (const row of document.querySelectorAll<HTMLElement>('tr[data-code]')) row.toggleAttribute('data-picked', row.dataset.code === picked);
    };
    select.addEventListener('change', draw);
    draw();
    requestAnimationFrame(() => { host.dataset.seen = ''; });
  }
}
customElements.define('season-points', SeasonPoints);
