import { count, TYRE_NAMES } from '../lib/format';
import type { Driver, Race } from '../lib/types';
import { load, make, onPick, setPick, shape } from './dom';

const TYRE_FILL: Record<string, string> = {
  S: 'var(--soft)', M: 'var(--medium)', H: 'var(--hard-bar)', I: 'var(--inter)', W: 'var(--wet)', '?': 'var(--rule)',
};
const LAP_MS = 650;
const GLIDE = { duration: 460, easing: 'cubic-bezier(0.22, 0.8, 0.24, 1)' };
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const list = new Intl.ListFormat('en', { type: 'conjunction' });

/** Index into a driver's per-lap arrays, or -1 if they had stopped running. */
const at = (d: Driver, lap: number) => {
  const guess = lap - d.lap[0];
  return d.lap[guess] === lap ? guess : d.lap.indexOf(lap);
};

class RaceReplay extends HTMLElement {
  private race!: Race;
  private lap = 1;
  private pick = '';
  private future = false;
  private playing = 0;
  private shown = '';
  private rows = new Map<string, HTMLLIElement>();
  private stopWatching?: () => void;

  private q = <T extends Element = HTMLElement>(sel: string) => this.querySelector<T>(sel)!;
  private get likelyAt() { return Number(this.dataset.likely); }
  private get boxAt() { return Number(this.dataset.box); }
  /** 'call' for a box call, 'likely' for the weaker one, else nothing. */
  private level(c: number | null) { return c === null ? '' : c >= this.boxAt ? 'call' : c >= this.likelyAt ? 'likely' : ''; }

  async connectedCallback() {
    // A link can point at a lap and a driver: ?lap=21&driver=VER
    const asked = new URLSearchParams(location.search);
    this.lap = Number(asked.get('lap')) || Number(this.dataset.lap) || 1;
    try {
      this.race = await load<Race>(this.dataset.src!);
    } catch {
      this.q('.loading').textContent = 'The race data did not load. Check your connection and reload the page.';
      return;
    }
    this.lap = Math.min(Math.max(Math.round(this.lap), 1), this.race.laps);
    this.pick = ([asked.get('driver')?.toUpperCase(), this.dataset.driver].find((c) => this.race.drivers.some((d) => d.code === c))) ?? this.race.drivers[0].code;
    this.setup();
    this.stopWatching = onPick((code) => {
      if (this.rows.has(code)) { this.pick = code; this.draw(); }
    });
    setPick(this.pick);
    this.draw();
  }

  disconnectedCallback() { this.pause(); this.stopWatching?.(); document.removeEventListener('part', this.rest); }

  /** Another part of the page came on screen: nobody is watching any more. */
  private rest = () => { if (this.playing && this.closest('[hidden]')) this.pause(); };

  private async share(button: HTMLButtonElement) {
    const link = new URL(button.dataset.page!, location.href);
    link.search = String(new URLSearchParams({ lap: String(this.lap), driver: this.pick }));
    const label = button.textContent;
    try { await navigator.clipboard.writeText(link.href); button.textContent = 'Link copied'; } catch { prompt('Copy this link', link.href); }
    setTimeout(() => { button.textContent = label; }, 2000);
  }

  private setup() {
    const slider = this.q<HTMLInputElement>('input[type=range]');
    const play = this.q<HTMLButtonElement>('.play');
    const spoiler = this.q<HTMLInputElement>('.spoiler input');
    const share = this.q<HTMLButtonElement>('.share');
    for (const el of [slider, play, spoiler, share]) el.disabled = false;
    share.addEventListener('click', () => void this.share(share));
    document.addEventListener('part', this.rest);
    slider.addEventListener('input', () => { const lap = Math.round(Number(slider.value)); this.pause(); this.go(lap); });
    play.addEventListener('click', () => (this.playing ? this.pause() : this.play()));
    spoiler.addEventListener('change', () => { this.future = spoiler.checked; this.toggleAttribute('data-future', this.future); this.draw(); });
    this.querySelector('.curve svg')?.addEventListener('click', (e) => {
      if (!(e instanceof MouseEvent)) return;
      const box = (e.currentTarget as Element).getBoundingClientRect();
      this.pause();
      this.go(Math.ceil(((e.clientX - box.left) / box.width) * this.race.laps));
    });

    const holder = this.q('.rows');
    holder.replaceChildren();
    for (const d of this.race.drivers) {
      const li = make('li');
      const button = make('button', 'row');
      button.type = 'button';
      button.title = `${d.name}, ${d.team}`;
      const code = make('span', 'code');
      const swatch = make('span', 'swatch');
      swatch.style.setProperty('--team', d.color);
      code.append(swatch, d.code);
      const rubber = make('span', 'rubber');
      rubber.append(make('span', 'tyre'), make('span', 'age'));
      const track = make('span', 'track');
      for (const cls of ['later', 'done']) {
        const svg = shape('svg', { class: cls, viewBox: `0 0 ${this.race.laps} 1`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
        svg.append(...this.stints(d));
        track.append(svg);
      }
      button.append(make('span', 'p'), code, make('span', 'gap'), rubber, track, make('span', 'chance'));
      button.addEventListener('click', () => setPick(d.code));
      li.append(button);
      this.rows.set(d.code, li);
      holder.append(li);
    }

    const { laps, sc, vsc } = this.race;
    const bands = [...sc, ...vsc].sort((a, b) => a - b).map((l) => {
      const [from, to] = [l - 1.5, l - 0.5].map((v) => `${((Math.min(Math.max(v, 0), laps - 1) / (laps - 1)) * 100).toFixed(2)}%`);
      return `transparent ${from}, var(--flag) ${from} ${to}, transparent ${to}`;
    });
    if (bands.length) this.style.setProperty('--neutral', `linear-gradient(90deg, ${bands.join(', ')})`);
  }

  private play() {
    if (this.lap >= this.race.laps) this.go(1);
    this.q('.play').textContent = 'Pause';
    this.dataset.playing = '';
    const slider = this.q<HTMLInputElement>('input[type=range]');
    slider.step = '0.01';
    const from = this.lap;
    let begun = 0;
    // The slider runs continuously; everything else changes once a lap.
    const tick = (now: number) => {
      begun ||= now;
      const at = from + (now - begun) / LAP_MS;
      if (Math.floor(at) > this.lap) this.go(Math.floor(at));
      if (this.lap >= this.race.laps) return this.pause();
      slider.value = String(at);
      this.playing = requestAnimationFrame(tick);
    };
    this.playing = requestAnimationFrame(tick);
  }

  private pause() {
    cancelAnimationFrame(this.playing);
    this.playing = 0;
    delete this.dataset.playing;
    const play = this.querySelector('.play'), slider = this.querySelector<HTMLInputElement>('input[type=range]');
    if (play) play.textContent = 'Play';
    if (slider) { slider.step = '1'; slider.value = String(this.lap); }
  }

  private go(lap: number) {
    this.lap = Math.min(Math.max(lap, 1), this.race.laps);
    this.draw();
  }

  private draw() {
    const { race, lap } = this;
    this.q<HTMLInputElement>('input[type=range]').value = String(lap);
    this.q('.lapcount').textContent = `Lap ${lap} of ${race.laps}`;
    const sc = race.sc.includes(lap), vsc = race.vsc.includes(lap);
    this.q('.status').toggleAttribute('data-flag', sc || vsc);
    // The words stay while the strip fades back.
    if (sc || vsc) this.q('.flag').textContent = sc ? 'Safety car: a stop costs much less time' : 'Virtual safety car: a stop costs less time';
    this.style.setProperty('--done', `${(lap / race.laps) * 100}%`);

    const order = [...race.drivers].sort((a, b) => this.rank(a) - this.rank(b));
    const holder = this.q('.rows');
    const focused = document.activeElement;
    const moved = order.some((d, i) => holder.children[i] !== this.rows.get(d.code));
    const before = moved && this.shown && !calm.matches ? new Map(order.map((d) => [d.code, this.rows.get(d.code)!.getBoundingClientRect().top])) : null;
    order.forEach((d, i) => {
      const li = this.rows.get(d.code)!;
      if (holder.children[i] !== li) holder.insertBefore(li, holder.children[i] ?? null);
      this.drawRow(d, li);
    });
    if (before) this.glide(before);
    if (focused instanceof HTMLElement && holder.contains(focused)) focused.focus({ preventScroll: true });

    const d = race.drivers.find((x) => x.code === this.pick)!;
    this.drawSide(d);
    this.drawCurve(d);
  }

  /** Rows slide from where they were to where they are; the car gaining places passes in front. */
  private glide(before: Map<string, number>) {
    const rows = [...this.rows];
    for (const [, li] of rows) for (const a of li.getAnimations()) a.cancel();
    const after = rows.map(([, li]) => li.getBoundingClientRect().top);
    rows.forEach(([code, li], i) => {
      const from = before.get(code)! - after[i];
      if (Math.abs(from) < 1) return;
      const z = from > 0 ? '2' : '1';
      li.animate([{ transform: `translateY(${from}px)`, zIndex: z }, { transform: 'none', zIndex: z }], GLIDE);
    });
  }

  /** Running cars by position; retired cars at the bottom, last to stop first. */
  private rank(d: Driver) {
    const i = at(d, this.lap);
    return i >= 0 ? (d.pos[i] ?? 50) : 1000 - d.lap[d.lap.length - 1];
  }

  private drawRow(d: Driver, li: HTMLLIElement) {
    const i = at(d, this.lap);
    const get = (s: string) => li.querySelector<HTMLElement>(s)!;
    get('button').setAttribute('aria-pressed', String(d.code === this.pick));
    const chance = get('.chance');
    const tyre = get('.tyre');
    if (i < 0) {
      get('.p').textContent = '';
      get('.gap').textContent = '';
      tyre.hidden = true;
      get('.age').textContent = '';
      chance.className = 'chance quiet';
      chance.textContent = 'Out';
    } else {
      get('.p').textContent = String(d.pos[i] ?? '');
      get('.gap').textContent = d.pos[i] === 1 ? 'Leader' : d.gap[i] === null ? '' : `+${d.gap[i]!.toFixed(1)}`;
      tyre.hidden = d.tyre[i] === '?';
      tyre.dataset.t = d.tyre[i];
      tyre.textContent = d.tyre[i];
      tyre.title = `${TYRE_NAMES[d.tyre[i]]} tyre`;
      get('.age').textContent = d.tyre[i] === '?' ? 'No data' : String(d.age[i]);
      const c = d.chance[i];
      const inPit = d.stops.includes(this.lap);
      chance.className = `chance ${inPit || c === null ? 'quiet' : this.level(c)}`;
      chance.textContent = inPit ? 'In pit' : c === null ? '' : `${c}%`;
    }
  }

  /** All stints of a driver as bars. How much of them shows is up to the clip on the row. */
  private stints(d: Driver) {
    const end = d.lap.length;
    let from = 0;
    return [...d.stops.map((s) => at(d, s) + 1), end].flatMap((to) => {
      if (to <= from) return [];
      const a = d.lap[from] - 1, b = d.lap[to - 1];
      const bar = shape('rect', { x: a, y: 0, height: 1, width: Math.max(b - a - (to === end ? 0 : 0.35), 0), style: `fill:${TYRE_FILL[d.tyre[from]] ?? TYRE_FILL['?']}` });
      from = to;
      return [bar];
    });
  }

  private drawSide(d: Driver) {
    const i = at(d, this.lap);
    const set = (s: string, text: string) => { const el = this.q(s); el.textContent = text; (el as HTMLElement).hidden = !text; };
    const left = this.race.laps - this.lap;
    const c = i < 0 ? null : d.chance[i];
    const inPit = d.stops.includes(this.lap);
    const level = inPit ? '' : this.level(c);
    const ahead = this.dataset.window;

    const code = this.q('.b-code');
    if (code.textContent !== d.code) {
      code.textContent = d.code;
      if (this.shown && !calm.matches) code.animate([{ transform: 'translateY(35%)', opacity: 0 }, { transform: 'none', opacity: 1 }], { ...GLIDE, duration: 300 });
    }
    this.q('.b-pos').textContent = i < 0 ? 'OUT' : `P${d.pos[i] ?? ''}`;
    this.q('.b-left').textContent = `L${left}`;
    const plate = this.q('.b-call');
    plate.textContent = inPit ? 'IN PIT' : c === null ? '–' : `${level === 'call' ? 'BOX ' : level === 'likely' ? 'LIKELY ' : ''}${c}%`;
    for (const name of ['call', 'likely']) plate.classList.toggle(name, level === name);
    this.q('.board').setAttribute('aria-label', `${d.name}, ${i < 0 ? 'out of the race' : d.pos[i] === null ? 'position not known' : `position ${d.pos[i]}`}, ${count(left, 'lap')} left${c === null ? '' : `, ${c}% pit chance`}`);

    for (const s of ['.n-rejoin', '.n-next', '.n-for', '.n-against']) set(s, '');
    if (i < 0) return set('.n-main', `${d.name} is out of the race.`);
    if (inPit) return set('.n-main', `${d.name} stops at the end of this lap.`);
    if (c === null) {
      return set('.n-main', this.race.scored ? 'No prediction on this lap.'
        : this.race.tyreData ? 'No predictions for this race. The model had no earlier season to learn from.'
          : 'No predictions for this race. The official feed lost its tyre data.');
    }
    set('.n-main', `${d.name}: ${c}% chance of a stop in the next ${ahead} laps.`);
    const drop = d.drop[i];
    if (drop !== null && d.pos[i] !== null && left > 0) {
      const near = d.behind[i];
      const traffic = near ? `, ${near[1].toFixed(1)}\u00a0s behind ${this.race.drivers[near[0]].code}` : '';
      set('.n-rejoin', drop === 0 ? 'A stop now would cost no places.' : `A stop now would mean rejoining around P${d.pos[i]! + drop}${traffic}.`);
    }
    const next = this.q('.n-next');
    next.hidden = c < 10 || !d.mix[i];
    if (!next.hidden) {
      next.replaceChildren('If they stop, the new tyre: ', ...(['S', 'M', 'H'] as const).map((t, k) => ({ t, p: d.mix[i]![k] })).sort((x, y) => y.p - x.p).map(({ t, p }) => {
        const part = make('span', 'option');
        const mark = make('span', 'tyre', t);
        mark.dataset.t = t;
        mark.title = `${TYRE_NAMES[t]} tyre`;
        part.append(mark, `${p}%`);
        return part;
      }));
    }
    const why = d.why[i] ?? [];
    const names = (sign: number) => why.filter(([, v]) => v * sign > 1).map(([g]) => this.race.reasons[g]);
    const up = names(1), down = names(-1);
    if (up.length) set('.n-for', `Raising the chance: ${list.format(up)}.`);
    if (down.length) set('.n-against', `Lowering it: ${list.format(down)}.`);
  }

  private drawCurve(d: Driver) {
    const svg = this.querySelector<SVGSVGElement>('.curve svg');
    if (!svg) { this.shown = d.code; return; }
    const { laps } = this.race;
    svg.querySelector<SVGRectElement>('#so-far rect')!.style.width = `${this.future ? laps : this.lap}px`;
    const now = svg.querySelector<SVGLineElement>('.now');
    if (now) { now.style.transform = `translateX(${this.lap - 0.5}px)`; now.style.opacity = this.future ? '1' : '0'; }
    if (this.shown === d.code) return;
    this.shown = d.code;

    const H = 100;
    svg.setAttribute('viewBox', `0 0 ${laps} ${H}`);
    const parts: Node[] = [];
    const thin = { 'vector-effect': 'non-scaling-stroke' };
    for (const s of d.stops) parts.push(shape('line', { x1: s - 0.5, x2: s - 0.5, y1: 0, y2: H, style: 'stroke:var(--ink);stroke-width:2', ...thin }));
    let run: string[] = [];
    let start = 0, last = 0;
    const flush = () => {
      if (run.length) {
        const path = run.join('L');
        parts.push(shape('path', { d: `M${start},${H}L${path}L${last},${H}Z`, style: 'fill:var(--call-soft)' }));
        parts.push(shape('path', { d: `M${path}`, style: 'fill:none;stroke:var(--call-ink);stroke-width:2', ...thin }));
      }
      run = [];
    };
    d.lap.forEach((l, i) => {
      const c = d.chance[i];
      if (c === null) return flush();
      last = l - 0.5;
      if (!run.length) start = last;
      run.push(`${last},${H - c}`);
    });
    flush();
    svg.querySelector('.past')!.replaceChildren(...parts);
    const mark = shape('line', { class: 'now', x1: 0, x2: 0, y1: 0, y2: H, style: `stroke:var(--call-ink);stroke-width:1;transition:transform var(--beat) linear;transform:translateX(${this.lap - 0.5}px);opacity:${this.future ? 1 : 0}`, ...thin });
    svg.querySelector('.whole')!.replaceChildren(
      shape('rect', { x: 0, y: 0, width: laps, height: H, fill: 'transparent' }),
      ...[this.likelyAt, this.boxAt].map((c) => shape('line', { x1: 0, x2: laps, y1: H - c, y2: H - c, style: 'stroke:var(--muted);stroke-width:1;stroke-dasharray:4 4', ...thin })),
      shape('line', { x1: 0, x2: laps, y1: H, y2: H, style: 'stroke:var(--rule);stroke-width:1', ...thin }),
      mark,
    );
    this.q('.curve figcaption').textContent = `${d.name}'s pit chance so far. Vertical lines are real stops, the dashed lines are ${this.likelyAt}% (stop likely) and ${this.boxAt}% (box).`;
  }
}

customElements.define('race-replay', RaceReplay);
