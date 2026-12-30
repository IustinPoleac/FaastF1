import { count, lapTime, median, signed, TYRE_NAMES } from '../lib/format';
import type { Driver, DriverDetail, Race, RaceDetail } from '../lib/types';
import { lapTicks, niceTicks } from '../lib/ticks';
import { GREY, heat, markHeat, Plot, type Line } from './charts';
import { getPick, load, make, onPick, setPick } from './dom';

const TYRE_LINE = { SOFT: 'var(--soft)', MEDIUM: 'var(--medium-line)', HARD: 'var(--hard-line)' } as const;
const INK = 'var(--ink)';
const RIVAL = 'var(--rival)';

const chanceStep = (c: number, likely: number, box: number) => (c >= box ? 'c5' : c >= likely ? 'c4' : c >= 10 ? 'c3' : c >= 5 ? 'c2' : 'c1');
const paceStep = (d: number) =>
  d <= -1.5 ? 'p1' : d <= -0.75 ? 'p2' : d <= -0.25 ? 'p3' : d < 0.25 ? 'p4' : d < 0.75 ? 'p5' : d < 1.5 ? 'p6' : 'p7';

type Car = Driver & { more: DriverDetail };
type Point = [number, number | null];

/** Every part of a race page except the replay and the track. Loads once the browser has time, so that all charts are ready to be opened or printed. */
class RaceLab extends HTMLElement {
  private race!: Race;
  private cars: Car[] = [];
  private byCode = new Map<string, Car>();
  private plots = new Map<string, Plot>();
  private rival = '';
  private stopWatching?: () => void;

  connectedCallback() {
    const start = () => void this.start();
    if ('requestIdleCallback' in window) requestIdleCallback(start, { timeout: 1500 }); else setTimeout(start, 300);
  }

  disconnectedCallback() { this.stopWatching?.(); }

  private host(name: string) { return this.querySelector<HTMLElement>(`[data-chart="${name}"]`); }

  private plot(name: string) {
    const host = this.host(name);
    if (!host) return null;
    let plot = this.plots.get(name);
    if (!plot) this.plots.set(name, plot = new Plot(host));
    return plot;
  }

  private async start() {
    try {
      const [race, detail] = await Promise.all([load<Race>(this.dataset.race!), load<RaceDetail>(this.dataset.detail!)]);
      this.race = race;
      this.cars = race.drivers.map((d, i) => ({ ...d, more: detail.drivers[i] }));
      this.byCode = new Map(this.cars.map((c) => [c.code, c]));
      this.drawWear(detail);
    } catch {
      for (const el of this.querySelectorAll('[data-chart]')) el.textContent = 'This chart did not load. Check your connection and reload the page.';
      return;
    }
    this.drawHeat();
    this.setupCompare();
    this.stopWatching = onPick(() => this.follow());
    if (!this.byCode.has(getPick())) setPick(this.cars[0].code);
    this.follow();
    this.dataset.ready = '';
    this.unroll();
  }

  /** Charts run from lap 1 to the end the first time they come on screen, the way the race did. */
  private unroll() {
    const watch = new IntersectionObserver((seen) => {
      for (const s of seen) if (s.isIntersecting) { (s.target as HTMLElement).dataset.seen = ''; watch.unobserve(s.target); }
    }, { rootMargin: '0px 0px -15%' });
    for (const chart of this.querySelectorAll('[data-chart]')) watch.observe(chart);
  }

  /** Redraw whatever depends on the selected driver. */
  private follow() {
    const me = this.byCode.get(getPick());
    if (!me) return;
    for (const name of ['chance', 'pace']) {
      const host = this.host(name);
      if (host) markHeat(host, me.code);
    }
    this.drawPositions(me);
    this.drawWearNow(me);
    this.drawCompare(me);
  }

  private drawHeat() {
    const { race } = this;
    const neutral = [...race.sc, ...race.vsc].sort((a, b) => a - b);
    const at = (car: Car, lap: number) => { const i = lap - car.lap[0]; return car.lap[i] === lap ? i : -1; };
    const grid = (value: (car: Car, i: number) => string) => this.cars.map((car) => ({
      id: car.code, stops: car.stops,
      steps: Array.from({ length: race.laps }, (_, k) => { const i = at(car, k + 1); return i < 0 ? '' : value(car, i); }),
    }));

    const chance = this.host('chance');
    if (chance) {
      heat(chance, grid((car, i) => (car.chance[i] === null ? '' : chanceStep(car.chance[i]!, Number(this.dataset.likely), Number(this.dataset.box)))), race.laps, neutral, (id, lap) => {
        const car = this.byCode.get(id)!, i = at(car, lap);
        if (i < 0) return '';
        const now = car.stops.includes(lap) ? 'stops' : car.chance[i] === null ? 'no prediction' : `${car.chance[i]}% pit chance`;
        return `${id}, lap ${lap}: ${now}, ${TYRE_NAMES[car.tyre[i]]} tyres ${count(car.age[i], 'lap')} old`;
      }, setPick);
    }

    const pace = this.host('pace');
    if (pace) {
      const typical = Array.from({ length: race.laps }, (_, k) => median(this.cars.flatMap((car) => {
        const i = at(car, k + 1);
        return i >= 0 && car.more.clean[i] === '1' && car.more.time[i] !== null ? [car.more.time[i]!] : [];
      })));
      const off = (car: Car, i: number) => {
        const base = typical[car.lap[i] - 1];
        return car.more.clean[i] === '1' && base !== null && car.more.time[i] !== null ? car.more.time[i]! - base : null;
      };
      heat(pace, grid((car, i) => { const d = off(car, i); return d === null ? '' : paceStep(d); }), race.laps, neutral, (id, lap) => {
        const car = this.byCode.get(id)!, i = at(car, lap);
        const d = i < 0 ? null : off(car, i);
        return i < 0 ? '' : d === null ? `${id}, lap ${lap}: not a clean lap` : `${id}, lap ${lap}: ${lapTime(car.more.time[i])}, ${signed(d, 2)} s against the field`;
      }, setPick);
    }
  }

  private drawPositions(me: Car) {
    const last = Math.max(this.cars.length, ...this.cars.map((c) => c.grid ?? 0));
    const lines: Line[] = this.cars.map((car) => {
      const mine = car === me;
      const start: Point[] = car.grid ? [[0, car.grid]] : [];
      return {
        id: car.code, label: car.code, color: mine ? INK : GREY, width: mine ? 4 : 1.75,
        points: [...start, ...car.lap.map((lap, i) => [lap, car.pos[i]] as Point)],
      };
    });
    lines.sort((a, b) => (a.width ?? 0) - (b.width ?? 0));
    // Only cars still running at the end get a label: retired cars stop mid-chart.
    for (const line of lines) if (line.points[line.points.length - 1][0] < this.race.laps - 3 && line.id !== me.code) delete line.label;
    this.plot('positions')?.draw({
      name: `Position of every car by lap. ${me.name} is highlighted.`,
      lines, flip: true, height: 90 + last * 18,
      x: [0, this.race.laps], y: [1, last],
      xTicks: lapTicks(this.race.laps).slice(1), yTicks: [1, 5, 10, 15, 20].filter((v) => v <= last),
      xTitle: 'Lap', yTitle: 'Position', shaded: [...this.race.sc, ...this.race.vsc],
      tip: (line, lap, pos) => `${this.byCode.get(line.id)!.name}: P${pos} ${lap === 0 ? 'on the grid' : `on lap ${lap}`}`,
      pick: setPick,
    });
  }

  private drawWear(detail: RaceDetail) {
    const sets = (Object.entries(detail.wear) as [keyof typeof TYRE_LINE, NonNullable<RaceDetail['wear']['SOFT']>][]).filter(([, w]) => w.curve.length > 1);
    if (!sets.length) return;
    const all = sets.flatMap(([, w]) => w.curve);
    const top = Math.max(1, ...all.map(([, v]) => v)), low = Math.min(0, ...all.map(([, v]) => v));
    const oldest = Math.max(...all.map(([age]) => age));
    const name = (c: string) => c.charAt(0) + c.slice(1).toLowerCase();
    this.plot('wear')?.draw({
      name: `Time lost by tyre age: ${sets.map(([c, w]) => `${c.toLowerCase()} ${w.curve[w.curve.length - 1][1]} s after ${w.curve[w.curve.length - 1][0]} laps`).join(', ')}`,
      lines: sets.map(([c, w]) => ({ id: c, label: name(c), color: TYRE_LINE[c], width: 2.5, points: w.curve })),
      height: 320, x: [0, oldest], y: [low, top],
      xTicks: niceTicks(0, oldest, 6), yTicks: niceTicks(low, top, 5), zero: true,
      yText: (v) => `${v} s`, xTitle: 'Laps on the tyre', yTitle: 'Slower than on new tyres',
      tip: (line, age, v) => `${name(line.id)}, ${count(age, 'lap')} old: ${signed(v, 2)} s a lap`,
    });
  }

  private drawWearNow(me: Car) {
    const host = this.host('wear-now');
    if (!host) return;
    const points = me.lap.map((lap, i) => [lap, me.more.clean[i] === '1' && me.more.wear[i] !== null ? me.more.wear[i]! / 1000 : null] as Point);
    const values = points.flatMap(([, v]) => (v === null ? [] : [v]));
    this.querySelector('[data-name="wear-now"]')!.textContent = me.name;
    const top = Math.max(0.2, ...values), low = Math.min(0, ...values);
    // Bridge single missing laps, but never a pit stop.
    const kept = points.filter(([lap, v]) => v !== null || me.stops.includes(lap));
    this.plot('wear-now')?.draw({
      name: `Estimated tyre wear of ${me.name} by lap`,
      lines: [{ id: me.code, color: INK, width: 2.5, points: kept }],
      height: 260, x: [1, this.race.laps], y: [low, top],
      xTicks: lapTicks(this.race.laps), yTicks: niceTicks(low, top, 4), zero: true, yText: (v) => `${v} s`,
      xTitle: 'Lap', yTitle: 'Seconds lost per lap of tyre age', marks: me.stops.map((x) => ({ x, color: INK })),
      shaded: [...this.race.sc, ...this.race.vsc],
      tip: (_, lap, v) => `Lap ${lap}: ${signed(v, 2)} s per lap`,
    });
  }

  private setupCompare() {
    const [a, b] = this.querySelectorAll<HTMLSelectElement>('.compare select');
    if (!a) return;
    a.addEventListener('change', () => setPick(a.value));
    b.addEventListener('change', () => { this.rival = b.value; this.follow(); });
  }

  /** The car the selected one is compared with: the reader's choice, else the teammate. */
  private opponent(me: Car) {
    const chosen = this.byCode.get(this.rival);
    if (chosen && chosen !== me) return chosen;
    return this.cars.find((c) => c.team === me.team && c !== me) ?? this.cars.find((c) => c !== me)!;
  }

  private drawCompare(me: Car) {
    const box = this.querySelector('.compare');
    if (!box) return;
    const other = this.opponent(me);
    const [a, b] = box.querySelectorAll<HTMLSelectElement>('select');
    a.value = me.code;
    b.value = other.code;
    const clean = (c: Car) => c.more.time.filter((t, i): t is number => c.more.clean[i] === '1' && t !== null);
    const best = (c: Car) => { const t = clean(c); return t.length ? Math.min(...t) : null; };
    const clock = (c: Car) => new Map(c.lap.map((lap, i) => [lap, c.more.clock[i]]));
    const mine = clock(me), theirs = clock(other);
    const gap: Point[] = [];
    for (let lap = 1; lap <= this.race.laps; lap++) {
      const x = mine.get(lap), y = theirs.get(lap);
      if (x != null && y != null) gap.push([lap, y - x]);
    }
    const ahead = gap.filter(([, g]) => g! > 0).length;

    const rows: [string, string, string][] = [
      ['Started', me.grid ? `P${me.grid}` : 'Pit lane', other.grid ? `P${other.grid}` : 'Pit lane'],
      ['Finished', this.result(me), this.result(other)],
      ['Laps ahead of the other', String(ahead), String(gap.length - ahead)],
      ['Best lap', lapTime(best(me)), lapTime(best(other))],
      ['Typical clean lap', lapTime(median(clean(me))), lapTime(median(clean(other)))],
      ['Tyres, in laps', this.plan(me), this.plan(other)],
    ];
    const body = box.querySelector('tbody')!;
    body.replaceChildren(...rows.map(([label, x, y]) => {
      const tr = make('tr');
      const th = make('th', '', label);
      th.scope = 'row';
      tr.append(th, make('td', '', x || 'None'), make('td', '', y || 'None'));
      return tr;
    }));
    box.querySelector('.who-a')!.textContent = me.name;
    box.querySelector('.who-b')!.textContent = other.name;

    if (!gap.length) return;
    const g = gap.map(([, v]) => v!);
    const low = Math.min(0, ...g), top = Math.max(0, ...g);
    this.plot('gap')?.draw({
      name: `Gap between ${me.name} and ${other.name} by lap. ${me.name} was ahead on ${ahead} of ${gap.length} laps.`,
      lines: [{ id: 'gap', color: INK, width: 2.5, points: gap }],
      height: 280, x: [1, this.race.laps], y: [low, top], zero: true,
      xTicks: lapTicks(this.race.laps), yTicks: niceTicks(low, top, 5), yText: (v) => `${signed(v)} s`,
      xTitle: 'Lap', yTitle: `Above zero, ${me.code} is ahead`,
      marks: [...me.stops.map((x) => ({ x, color: INK })), ...other.stops.map((x) => ({ x, color: RIVAL }))],
      tip: (_, lap, v) => `Lap ${lap}: ${v >= 0 ? me.code : other.code} ahead by ${Math.abs(v).toFixed(1)} s`,
    });

    // A stop breaks the line; a single lap spoilt by traffic does not.
    const pace = (c: Car) => c.lap.flatMap((lap, i): Point[] => {
      if (c.stops.includes(lap)) return [[lap, null]];
      const t = c.more.time[i];
      return c.more.clean[i] === '1' && t !== null ? [[lap, t]] : [];
    });
    const times = [...clean(me), ...clean(other)].sort((x, y) => x - y);
    if (!times.length) return;
    const slowest = times[Math.floor(times.length * 0.98)];
    this.plot('laps')?.draw({
      name: `Clean lap times of ${me.name} and ${other.name}`,
      lines: [
        { id: other.code, label: other.code, color: RIVAL, width: 2, points: pace(other).filter(([, t]) => t === null || t <= slowest) },
        { id: me.code, label: me.code, color: INK, width: 2.5, points: pace(me).filter(([, t]) => t === null || t <= slowest) },
      ],
      height: 300, x: [1, this.race.laps], y: [times[0], slowest],
      xTicks: lapTicks(this.race.laps), yTicks: niceTicks(times[0], slowest, 4), yText: (v) => lapTime(v).slice(0, -2),
      xTitle: 'Lap', yTitle: 'Lap time',
      tip: (line, lap, v) => `${line.id}, lap ${lap}: ${lapTime(v)}`,
    });
  }

  private result(c: Car) { return /^\d+$/.test(c.classified) ? `P${c.classified}` : `Out after lap ${c.lap[c.lap.length - 1]}`; }
  private plan(c: Car) { return c.plan.map(([t, n], i) => `${i ? '' : 'Started on '}${TYRE_NAMES[t]} for ${n}`).join(', then '); }
}

customElements.define('race-lab', RaceLab);
