import type { TrackData } from '../lib/types';
import { spotAt, spotsOf, type Spot } from '../lib/track';
import { getPick, load, make, onPick } from './dom';

const RISE = 8;            // climbs and dips are drawn this many times larger
const TILT = 0.72;
const ABOVE = Math.PI / 2;
const LETTERS = "'Sofia Sans Extra Condensed Variable', 'Arial Narrow', sans-serif";
const COLOURS = ['paper', 'ink', 'muted', 'rule', 'call', 'few', 'some', 'many', 'board', 'board-rail'] as const;

interface Pass { at: number; lap: number; who: string; whom: string; place: number; held: boolean; spot: number }
type Point = [number, number, number];
type Box = [number, number, number, number];

/** The circuit in 3D. Where more cars were passed, its surface is wider and stronger in colour. */
class RaceTrack extends HTMLElement {
  private data!: TrackData;
  private spots: Spot[] = [];
  private passes: Pass[] = [];
  private normals: [number, number][] = [];
  private room: [number[], number[]] = [[], []];
  private outward = 1;
  private names = new Map<string, string>();
  private lap = 0;
  private who = '';
  private spot: number | null = null;
  private turn = 0;
  private tilt = TILT;
  private goal = TILT;
  private frame = 0;
  private hits: { spot: number; x: number; w: number; y0: number; y1: number }[] = [];
  private colour = {} as Record<(typeof COLOURS)[number], string>;
  private quiet = matchMedia('(prefers-reduced-motion: reduce)');
  private undo: (() => void)[] = [];

  private q = <T extends HTMLElement = HTMLElement>(sel: string) => this.querySelector<T>(sel)!;
  private get canvas() { return this.q<HTMLCanvasElement>('canvas'); }

  connectedCallback() {
    const watch = new IntersectionObserver((seen) => {
      if (!seen.some((s) => s.isIntersecting)) return;
      watch.disconnect();
      void this.start();
    }, { rootMargin: '800px' });
    watch.observe(this);
  }

  disconnectedCallback() { for (const stop of this.undo) stop(); }

  private async start() {
    try {
      this.data = await load<TrackData>(this.dataset.src!);
    } catch {
      this.q('.track-note').textContent = 'The track did not load. Check your connection and reload the page.';
      return;
    }
    const { track, passes } = this.data;
    const n = track.length;
    this.spots = spotsOf(this.data);
    this.passes = passes.map(([at, lap, who, whom, place, held]) => ({ at, lap, who, whom, place, held: held === 1, spot: spotAt(this.spots, at) })).sort((a, b) => a.lap - b.lap);
    this.normals = track.map((_, i) => {
      const a = track[(i - 4 + n) % n], b = track[(i + 4) % n], size = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      return [(b[1] - a[1]) / size, -(b[0] - a[0]) / size];
    });
    // How tight each bend is, positive to the left: the coloured surface must not fold over inside a hairpin.
    const near = 5, step = this.data.length / n;
    const bend = track.map((t, i) => {
      const a = track[(i - near + n) % n], b = track[(i + near) % n];
      const turn = Math.atan2(b[1] - t[1], b[0] - t[0]) - Math.atan2(t[1] - a[1], t[0] - a[0]);
      return Math.atan2(Math.sin(turn), Math.cos(turn)) / (near * step);
    });
    // Room on each side of the line, narrowed gradually. The normal points right, so a left bend is tight on the other side.
    const around = [-4, -3, -2, -1, 0, 1, 2, 3, 4];
    this.room = [1, -1].map((side) => {
      const free = bend.map((b) => (b * side < 0 ? Math.min(150, 0.75 / Math.abs(b)) : 150));
      const least = free.map((_, i) => Math.min(...around.map((k) => free[(i + k + n) % n])));
      return least.map((_, i) => around.reduce((sum, k) => sum + least[(i + k + n) % n], 0) / around.length);
    }) as [number[], number[]];
    this.outward = Math.sign(track.reduce((sum, t, i) => { const m = track[(i + 1) % n]; return sum + t[0] * m[1] - m[0] * t[1]; }, 0));
    this.turn = this.bestTurn();
    this.setup();
    this.readColours();
    this.write();
    this.redraw();
    void document.fonts?.ready.then(() => this.redraw());
    this.dataset.ready = '';
  }

  /** Near the usual map direction, but turned so the track fills the frame. */
  private bestTurn() {
    const usual = (this.data.rotation * Math.PI) / 180;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    let best = usual, most = 0;
    for (let d = -35; d <= 35; d += 5) {
      const a = usual + (d * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
      const xs = this.data.track.map(([x, y]) => x * c - y * s), ys = this.data.track.map(([x, y]) => (x * s + y * c) * Math.sin(TILT));
      const k = Math.min(w / (Math.max(...xs) - Math.min(...xs)), h / (Math.max(...ys) - Math.min(...ys))) * (1 - Math.abs(d) / 300);
      if (k > most) { most = k; best = a; }
    }
    return best;
  }

  private setup() {
    const who = this.q<HTMLSelectElement>('.by select');
    for (const o of who.options) if (o.value) this.names.set(o.value, o.textContent!);
    const count = new Map<string, number>();
    for (const p of this.passes) count.set(p.who, (count.get(p.who) ?? 0) + 1);
    for (const o of [...who.options]) if (o.value) { const c = count.get(o.value) ?? 0; o.textContent += ` (${c})`; o.disabled = !c; }
    who.addEventListener('change', () => { this.who = who.value; this.write(); this.redraw(); });
    const slider = this.q<HTMLInputElement>('input[type=range]');
    this.lap = Number(slider.max);
    slider.addEventListener('input', () => { this.lap = Number(slider.value); this.write(); this.redraw(); });
    const [solid, flat] = this.querySelectorAll<HTMLButtonElement>('.views button');
    solid.addEventListener('click', () => this.look(TILT));
    flat.addEventListener('click', () => this.look(ABOVE));

    const canvas = this.canvas;
    let from: { x: number; y: number; turn: number; tilt: number; moved: boolean } | null = null;
    canvas.addEventListener('pointerdown', (e) => {
      from = { x: e.clientX, y: e.clientY, turn: this.turn, tilt: this.goal, moved: false };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!from) return;
      const dx = e.clientX - from.x, dy = e.clientY - from.y;
      if (Math.abs(dx) + Math.abs(dy) > 5) from.moved = true;
      if (!from.moved) return;
      this.turn = from.turn - dx * 0.008;
      // A finger moving up or down scrolls the page, so only a mouse tilts.
      if (e.pointerType === 'mouse') this.look(Math.max(0.3, Math.min(ABOVE, from.tilt + dy * 0.006)), true);
      this.redraw();
    });
    canvas.addEventListener('pointerup', (e) => {
      if (from && !from.moved) {
        const box = canvas.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
        const hit = this.hits.findLast((h) => Math.abs(h.x - x) <= h.w && y >= h.y0 && y <= h.y1);
        this.choose(!hit || hit.spot === this.spot ? null : hit.spot);
      }
      from = null;
    });
    canvas.addEventListener('pointercancel', () => { from = null; });

    const size = new ResizeObserver(() => this.redraw());
    size.observe(canvas);
    const repaint = () => { this.readColours(); this.redraw(); };
    const theme = new MutationObserver(repaint);
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const system = matchMedia('(prefers-color-scheme: dark)');
    system.addEventListener('change', repaint);
    this.undo.push(() => size.disconnect(), () => theme.disconnect(), () => system.removeEventListener('change', repaint), onPick(() => this.write()));
  }

  private look(tilt: number, now = false) {
    this.goal = tilt;
    if (now) this.tilt = tilt;
    const above = tilt > 1.35;
    this.querySelectorAll('.views button').forEach((b, i) => b.setAttribute('aria-pressed', String((i === 1) === above)));
    this.redraw();
  }

  private choose(spot: number | null) { this.spot = spot; this.write(); this.redraw(); }

  private shown() { return this.passes.filter((p) => p.lap <= this.lap && (!this.who || p.who === this.who)); }

  /** The board, the list of passes and the count per corner. */
  private write() {
    const list = this.shown();
    const last = Number(this.q<HTMLInputElement>('input[type=range]').max);
    this.q('output').textContent = `Lap ${this.lap}`;
    const held = list.filter((p) => p.held).length;
    this.q('.sum').textContent = list.length
      ? `${list.length} ${list.length === 1 ? 'pass' : 'passes'} ${this.lap < last ? `up to lap ${this.lap}` : 'in the race'}${this.who ? ` by ${this.names.get(this.who)}` : ''}, ${held === list.length ? 'all' : held} still good at the end of the lap.`
      : 'No passes in this selection.';

    const per = this.spots.map((s, i) => ({ s, i, all: list.filter((p) => p.spot === i) })).filter((x) => x.all.length).sort((a, b) => b.all.length - a.all.length);
    const most = Math.max(1, ...per.map((x) => x.all.length));
    this.q('.spots').replaceChildren(...per.map(({ s, i, all }) => {
      const button = make('button');
      button.type = 'button';
      button.setAttribute('aria-pressed', String(this.spot === i));
      const bar = make('span', 'spot-bar');
      const kept = all.filter((p) => p.held).length;
      for (const [cls, v] of [['kept', kept], ['lost', all.length - kept]] as const) { const e = make('i', cls); e.style.width = `${(v / most) * 100}%`; bar.append(e); }
      button.append(make('span', '', s.name), bar, make('b', '', String(all.length)));
      button.addEventListener('click', () => this.choose(this.spot === i ? null : i));
      return button;
    }));

    const chosen = this.spot === null ? list : list.filter((p) => p.spot === this.spot);
    this.q('.t-place').textContent = this.spot === null ? 'All' : this.spots[this.spot].short;
    this.q('.t-count').replaceChildren(String(chosen.length), make('small', '', chosen.length === 1 ? 'pass' : 'passes'));
    const followed = getPick();
    this.q('.passes').replaceChildren(...chosen.map((p) => {
      const li = make('li', p.who === followed || p.whom === followed ? 'me' : '');
      const names = make('b', '', `${p.who} past ${p.whom}`);
      names.title = `${this.names.get(p.who) ?? p.who} past ${this.names.get(p.whom) ?? p.whom}`;
      li.append(make('span', '', `Lap ${p.lap}`), names, make('span', '', `${p.held ? '' : 'briefly '}P${p.place}`));
      return li;
    }));
  }

  /** A canvas cannot read CSS colours that depend on the theme, so ask the browser for each one. */
  private readColours() {
    const probe = this.appendChild(make('i'));
    for (const name of COLOURS) { probe.style.color = `var(--${name})`; this.colour[name] = getComputedStyle(probe).color; }
    probe.remove();
  }

  private ramp(v: number) {
    const { few, some, many } = this.colour;
    const [from, to, t] = v < 0.5 ? [few, some, v * 2] : [some, many, Math.min(1, v * 2 - 1)];
    const parts = (c: string) => c.match(/[\d.]+/g)!.slice(0, 3).map(Number);
    const a = parts(from), b = parts(to);
    return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join()})`;
  }

  /** Passes near each point of the lap, spread over about 100 m: the data is not exact to the metre. */
  private density(list: Pass[]) {
    const { track, length } = this.data;
    const n = track.length, out = new Float32Array(n), wide = 100 / (length / n);
    for (const p of list) {
      const centre = (p.at / length) * n;
      for (let o = Math.ceil(-3 * wide); o <= 3 * wide; o++) {
        const i = Math.round(centre) + o;
        out[((i % n) + n) % n] += Math.exp(-((i - centre) ** 2) / (2 * wide * wide));
      }
    }
    return out;
  }

  private redraw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (Math.abs(this.goal - this.tilt) > 0.004) {
        this.tilt += (this.goal - this.tilt) * (this.quiet.matches ? 1 : 0.16);
        this.redraw();
      }
      this.draw();
    });
  }

  private draw() {
    const { canvas, colour } = this;
    const g = canvas.getContext('2d')!;
    const ratio = Math.min(devicePixelRatio || 1, 2), W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * ratio) || canvas.height !== Math.round(H * ratio)) { canvas.width = Math.round(W * ratio); canvas.height = Math.round(H * ratio); }
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, W, H);

    const { track, length } = this.data;
    const n = track.length, small = W < 560;
    const c = Math.cos(this.turn), s = Math.sin(this.turn), up = Math.sin(this.tilt), side = Math.cos(this.tilt);
    const above = Math.max(0, Math.min(1, (this.tilt - 1.2) / 0.35));
    const low = -Math.max(40, 0.2 * RISE * Math.max(...track.map((t) => t[2])));
    const turned = (x: number, y: number, z: number): Point => [x * c - y * s, (x * s + y * c) * up + z * side, (x * s + y * c) * side - z * up];

    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y, z] of track) for (const h of [z * RISE, low]) {
      const q = turned(x, y, h);
      x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
    }
    const room = small ? 72 : 130;
    y1 += ((small ? 40 : 60) * (x1 - x0)) / (W - room);
    const k = Math.min((W - room) / (x1 - x0), (H - (small ? 60 : 96) - above * (small ? 10 : 50)) / (y1 - y0));
    const at = (x: number, y: number, z: number): Point => { const q = turned(x, y, z); return [W / 2 + (q[0] - (x0 + x1) / 2) * k, H / 2 - (q[1] - (y0 + y1) / 2) * k, q[2]]; };
    const height = (i: number) => track[i % n][2] * RISE;
    const fill = (points: Point[], style: string) => {
      g.beginPath();
      points.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
      g.closePath();
      g.fillStyle = g.strokeStyle = style;
      g.lineWidth = 1.2;
      g.fill();
      g.stroke();
    };

    const list = this.shown();
    // One scale for the whole race, so moving the lap slider lets the colours grow.
    const peak = Math.max(this.who ? 2.5 : 6, ...this.density(this.who ? this.passes.filter((p) => p.who === this.who) : this.passes));
    const all = this.density(list), chosen = this.spot === null ? all : this.density(list.filter((p) => p.spot === this.spot));
    const order = Array.from({ length: Math.ceil(n / 2) }, (_, i) => i * 2)
      .map((i) => ({ i, far: at(track[i][0], track[i][1], 0)[2] })).sort((a, b) => b.far - a.far).map((o) => o.i);
    g.lineJoin = g.lineCap = 'round';

    // A wall down to the ground shows the climbs.
    g.globalAlpha = 1 - above;
    if (above < 1) for (const i of order) {
      const a = track[i], b = track[(i + 2) % n];
      fill([at(a[0], a[1], height(i)), at(b[0], b[1], height(i + 2)), at(b[0], b[1], low), at(a[0], a[1], low)], colour.rule);
    }
    g.globalAlpha = 1;
    // The surface: wider and stronger where more cars were passed.
    const widest = 0.017 * length;
    for (const i of order) {
      const j = (i + 2) % n, total = all[i] / peak, mine = (chosen[i] + chosen[j]) / 2 / peak;
      const style = mine > 0.03 && mine >= 0.4 * total ? this.ramp(mine) : total > 0.03 ? colour.rule : null;
      if (!style) continue;
      const edge = (m: number, sign: number) => {
        const [x, y] = this.normals[m];
        const w = Math.min(this.room[sign > 0 ? 0 : 1][m], 12 + widest * Math.min(1, all[m] / peak));
        return at(track[m][0] + sign * x * w, track[m][1] + sign * y * w, height(m));
      };
      fill([edge(i, 1), edge(j, 1), edge(j, -1), edge(i, -1)], style);
    }
    g.strokeStyle = colour.ink;
    for (const i of order) {
      const a = track[i], b = track[(i + 2) % n], p = at(a[0], a[1], height(i)), q = at(b[0], b[1], height(i + 2));
      g.lineWidth = all[i] > 0.03 * peak ? Math.max(1.5, W / 520) : Math.max(2.5, W / 240);
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke();
    }
    this.label(g, at, height, list, all, { W, H, k, up, above, small });
  }

  /** One plate per place, like a pit board. Busiest first; others move aside. */
  private label(
    g: CanvasRenderingContext2D, at: (x: number, y: number, z: number) => Point, height: (i: number) => number, list: Pass[], all: Float32Array,
    { W, H, k, up, above, small }: { W: number; H: number; k: number; up: number; above: number; small: boolean },
  ) {
    const { track, length } = this.data;
    const { colour, spot: picked } = this;
    const n = track.length, flat = above > 0.5;
    const index = (metres: number) => Math.round((metres / length) * n) % n;
    const boxes: Box[] = [];
    const clash = (x: number, y: number, w: number, h: number) => boxes.some((b) => x < b[0] + b[2] + 5 && x + w + 5 > b[0] && y < b[1] + b[3] + 5 && y + h + 5 > b[1]);
    this.hits = [];
    g.textBaseline = 'middle';

    // Plain names for the start line and the corners where nobody was passed.
    const tag = (metres: number, text: string, must: boolean) => {
      const i = index(metres), t = track[i], [nx, ny] = this.normals[i], off = ((small ? 26 : 40) / k) * this.outward;
      const p = at(t[0] + nx * off, t[1] + (ny * off) / Math.max(up, 0.55), height(i) * (1 - above));
      g.font = `700 ${small ? 14 : 17}px ${LETTERS}`;
      const w = g.measureText(text).width + 10, box: Box = [p[0] - w / 2, p[1] - 10, w, 20];
      if (!must && clash(...box)) return;
      boxes.push(box);
      g.textAlign = 'center';
      g.fillStyle = colour.muted;
      g.fillText(text, p[0], p[1] + 1);
    };
    tag(0, 'Start', true);

    const small1 = small ? 14 : 18, big = small ? 19 : 26;
    const name = `700 ${small1}px ${LETTERS}`, number = `900 ${big}px ${LETTERS}`;
    const plates: { i: number; count: number; foot: Point; x: number; y: number; w: number; h: number; first: number }[] = [];
    const per = this.spots.map((s, i) => ({ s, i, mine: list.filter((p) => p.spot === i) })).sort((a, b) => b.mine.length - a.mine.length);
    // On a phone only the busiest places fit; the list below has them all.
    const limit = small ? 6 : 12;
    per.forEach(({ s, i, mine }, rank) => {
      if (!mine.length) return;
      const near = this.density(mine);
      const m = near.indexOf(Math.max(...near)), t = track[m], foot = at(t[0], t[1], height(m));
      for (let q = 0; q < n; q += 5) if (all[q] > 0.3 && spotAt(this.spots, (q / n) * length) === i) {
        const o = at(track[q][0], track[q][1], height(q));
        this.hits.push({ spot: i, x: o[0], w: 12, y0: o[1] - 12, y1: o[1] + 12 });
      }
      if (rank >= limit && picked !== i) return;
      g.font = name;
      const first = g.measureText(s.short).width;
      g.font = number;
      const w = first + g.measureText(String(mine.length)).width + (small ? 17 : 24), h = big + 8;
      let x = foot[0] - w / 2, y = foot[1] - (small ? 30 : 48) - h, dx = 0, dy = -8;
      if (flat) { // from above, plates sit outside the track instead of over it
        const [nx, ny] = this.normals[m], e = at(t[0] + nx * this.outward * 100, t[1] + ny * this.outward * 100, height(m));
        const vx = e[0] - foot[0], vy = e[1] - foot[1], size = Math.hypot(vx, vy) || 1, out = small ? 22 : 44;
        x += (vx / size) * (out + w / 2); y = foot[1] - h / 2 + (vy / size) * (out + h / 2); dx = (vx / size) * 8; dy = (vy / size) * 8;
      }
      const inside = () => { x = Math.max(3, Math.min(W - w - 3, x)); y = Math.max(3, Math.min(H - h - 3, y)); };
      inside();
      for (let tries = 0; tries < 20 && clash(x, y, w, h); tries++) { x += dx; y += dy; inside(); }
      if (clash(x, y, w, h) && picked !== i) return;
      boxes.push([x, y, w, h]);
      plates.push({ i, count: mine.length, foot, x, y, w, h, first });
    });
    per.forEach(({ s, mine }) => { if (!mine.length) tag((s.at + s.end) / 2, s.short, false); });

    g.strokeStyle = g.fillStyle = colour.ink;
    g.lineWidth = 1.5;
    for (const p of plates) {
      g.globalAlpha = picked === null || picked === p.i ? 1 : 0.35;
      g.beginPath(); g.moveTo(p.foot[0], p.foot[1]);
      g.lineTo(flat ? p.x + p.w / 2 : p.foot[0], flat ? p.y + p.h / 2 : p.y + p.h); g.stroke();
      g.beginPath(); g.arc(p.foot[0], p.foot[1], small ? 2.5 : 3.5, 0, 7); g.fill();
    }
    g.textAlign = 'left';
    for (const p of plates.reverse()) {
      const on = picked === p.i;
      g.globalAlpha = 1;
      g.fillStyle = on ? colour.call : colour.board;
      g.fillRect(p.x, p.y, p.w, p.h);
      g.strokeStyle = on ? colour.call : colour['board-rail'];
      g.lineWidth = 1;
      g.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);
      if (picked !== null && !on) g.globalAlpha = 0.75;
      g.fillStyle = on ? '#fff' : '#c9c9d1';
      g.font = name;
      g.fillText(this.spots[p.i].short, p.x + (small ? 6 : 9), p.y + p.h / 2 + 2);
      g.fillStyle = '#fff';
      g.font = number;
      g.fillText(String(p.count), p.x + p.first + (small ? 11 : 16), p.y + p.h / 2 + 1);
      this.hits.push({ spot: p.i, x: p.x + p.w / 2, w: p.w / 2 + 4, y0: p.y - 4, y1: p.y + p.h + 4 });
    }
    g.globalAlpha = 1;
  }
}

customElements.define('race-track', RaceTrack);
