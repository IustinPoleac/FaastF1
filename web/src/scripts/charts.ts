import { lapTicks } from '../lib/ticks';
import { make, shape } from './dom';

/** One floating label for every chart on the page. */
let tip: HTMLDivElement | undefined;
let undo: (() => void) | undefined;
const hideTip = () => {
  if (tip) tip.hidden = true;
  undo?.();
  undo = undefined;
};
/** `after` puts back what the chart changed to point at the value. */
const showTip = (text: string, x: number, y: number, after?: () => void) => {
  if (!tip) {
    tip = document.body.appendChild(make('div', 'tip'));
    // A finger hides what it points at, so on a touch screen the label stays after a tap. It goes when the
    // reader does anything else. Browsers do not always say that a finger has left the chart.
    addEventListener('scroll', hideTip, { capture: true, passive: true });
    addEventListener('pointerdown', hideTip, { capture: true });
    addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTip(); });
    addEventListener('resize', hideTip);
    addEventListener('pagehide', hideTip);
    document.addEventListener('part', hideTip);
  }
  undo = after;
  tip.textContent = text;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  const left = x + 14 + box.width > innerWidth ? x - box.width - 14 : x + 14;
  tip.style.transform = `translate(${Math.max(4, left)}px, ${Math.max(4, y - box.height - 10)}px)`;
};
/**
 * After a tap, Safari also reports a mouse at that spot, and again each time the page has scrolled. That one would
 * bring the label back over whatever is there now. A real mouse is somewhere else than it was.
 */
const last = { x: NaN, y: NaN };
addEventListener('mousemove', (e) => { last.x = e.clientX; last.y = e.clientY; }, { capture: true, passive: true });
const noHover = matchMedia('(any-hover: none)');
const unmoved = (e: PointerEvent) =>
  e.type === 'pointermove' && e.pointerType === 'mouse' && (noHover.matches || Math.hypot(e.clientX - last.x, e.clientY - last.y) < 2);

/** A mouse that leaves the chart is done with it. A finger always leaves, the moment it is lifted. */
const leave = (e: PointerEvent) => { if (e.pointerType === 'mouse') hideTip(); };

export interface Line {
  id: string;
  /** Shown beside the end of the line when set. */
  label?: string;
  points: [number, number | null][];
  color: string;
  width?: number;
  dash?: string;
  dots?: boolean;
}
export interface LineChart {
  name: string;
  lines: Line[];
  x: [number, number];
  y: [number, number];
  /** Put small values at the top, as in a running order. */
  flip?: boolean;
  height: number;
  xTicks: number[];
  yTicks: number[];
  xText?: (v: number) => string;
  yText?: (v: number) => string;
  xTitle: string;
  yTitle: string;
  /** Laps to shade: safety car periods. */
  shaded?: number[];
  marks?: { x: number; color: string }[];
  zero?: boolean;
  tip: (line: Line, x: number, y: number) => string;
  pick?: (id: string) => void;
}

/** A line chart that redraws at the size of its box, so text never stretches. */
export class Plot {
  private chart?: LineChart;
  private svg = shape('svg', { role: 'img' }) as SVGSVGElement;
  private place = { sx: (v: number) => v, sy: (v: number) => v, width: 0 };

  constructor(private host: HTMLElement) {
    host.replaceChildren(this.svg);
    host.classList.add('plot');
    new ResizeObserver(() => { if (this.chart && host.clientWidth !== this.place.width) this.draw(this.chart); }).observe(host);
    this.svg.addEventListener('pointermove', (e) => this.hover(e));
    this.svg.addEventListener('pointerdown', (e) => this.hover(e));
    this.svg.addEventListener('pointerleave', leave);
    this.svg.addEventListener('click', (e) => {
      const hit = this.nearest(e);
      if (hit) this.chart?.pick?.(hit.line.id);
    });
  }

  draw(chart: LineChart) {
    this.chart = chart;
    const width = this.host.clientWidth;
    if (!width) return;
    const labels = chart.lines.filter((l) => l.label);
    const left = 48, right = labels.length ? 10 + 9 * Math.max(...labels.map((l) => l.label!.length)) : 10;
    const top = 26, bottom = 44, { height } = chart;
    const span = (a: [number, number], from: number, to: number) => (v: number) => from + ((v - a[0]) / (a[1] - a[0] || 1)) * (to - from);
    const sx = span(chart.x, left, width - right);
    const sy = chart.flip ? span(chart.y, top, height - bottom) : span(chart.y, height - bottom, top);
    this.place = { sx, sy, width };
    this.svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    this.svg.setAttribute('height', String(height));
    this.svg.setAttribute('aria-label', chart.name);

    const parts: Node[] = [shape('rect', { width, height, fill: 'transparent' })];
    for (const lap of chart.shaded ?? []) {
      const a = Math.max(sx(lap - 1), left);
      parts.push(shape('rect', { x: a, y: top, width: Math.max(sx(lap) - a, 1), height: height - top - bottom, class: 'shade' }));
    }
    for (const v of chart.yTicks) {
      parts.push(shape('line', { x1: left, x2: width - right, y1: sy(v), y2: sy(v), class: chart.zero && v === 0 ? 'zero' : 'grid' }));
      parts.push(shape('text', { x: left - 8, y: sy(v) + 5, 'text-anchor': 'end' }, chart.yText?.(v) ?? String(v)));
    }
    for (const v of chart.xTicks) parts.push(shape('text', { x: sx(v), y: height - bottom + 20, 'text-anchor': 'middle' }, chart.xText?.(v) ?? String(v)));
    parts.push(shape('text', { x: 0, y: 12 }, chart.yTitle));
    parts.push(shape('text', { x: width - right, y: height - 6, 'text-anchor': 'end' }, chart.xTitle));
    for (const m of chart.marks ?? []) parts.push(shape('line', { x1: sx(m.x), x2: sx(m.x), y1: top, y2: height - bottom, style: `stroke:${m.color}`, class: 'mark' }));

    for (const line of chart.lines) {
      parts.push(shape('path', {
        d: this.path(line), fill: 'none', 'stroke-width': line.width ?? 1.5, 'stroke-linejoin': 'round',
        ...(line.dash ? { 'stroke-dasharray': line.dash } : {}), style: `stroke:${line.color}`,
      }));
      if (line.dots) for (const [x, y] of line.points) if (y !== null) parts.push(shape('circle', { cx: sx(x), cy: sy(y), r: 3, style: `fill:${line.color}` }));
    }
    // End labels, pushed apart so they never sit on top of each other.
    const ends = labels.flatMap((l) => {
      const end = l.points.findLast(([, y]) => y !== null);
      return end ? [{ l, y: sy(end[1]!) }] : [];
    }).sort((a, b) => a.y - b.y);
    ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 16); });
    const over = ends.length ? ends[ends.length - 1].y - (height - bottom + 4) : 0;
    if (over > 0) for (let i = ends.length - 1, limit = height - bottom + 4; i >= 0; i--, limit -= 16) ends[i].y = Math.min(ends[i].y, limit);
    for (const { l, y } of ends) parts.push(shape('text', { x: width - right + 7, y: y + 5, class: (l.width ?? 0) > 2 ? 'end strong' : 'end' }, l.label!));
    this.svg.replaceChildren(...parts);
  }

  private path(line: Line) {
    const { sx, sy } = this.place;
    let d = '', down = false;
    for (const [x, y] of line.points) {
      if (y === null) { down = false; continue; }
      d += `${down ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
      down = true;
    }
    return d;
  }

  private nearest(e: MouseEvent) {
    if (!this.chart) return null;
    const box = this.svg.getBoundingClientRect();
    const px = e.clientX - box.left, py = e.clientY - box.top;
    const { sx, sy } = this.place;
    let best: { line: Line; x: number; y: number; far: number } | null = null;
    for (const line of this.chart.lines) {
      for (const [x, y] of line.points) {
        if (y === null) continue;
        const far = Math.abs(sx(x) - px) * 3 + Math.abs(sy(y) - py);
        if (!best || far < best.far) best = { line, x, y, far };
      }
    }
    return best;
  }

  private hover(e: PointerEvent) {
    if (unmoved(e)) return;
    const hit = this.nearest(e);
    this.svg.querySelector('.near')?.remove();
    if (!hit || !this.chart) return hideTip();
    const g = shape('g', { class: 'near' });
    g.append(
      shape('path', { d: this.path(hit.line), fill: 'none', 'stroke-width': 3, style: `stroke:${hit.line.color === GREY ? 'var(--muted)' : hit.line.color}` }),
      shape('circle', { cx: this.place.sx(hit.x), cy: this.place.sy(hit.y), r: 5, class: 'dot' }),
    );
    this.svg.append(g);
    showTip(this.chart.tip(hit.line, hit.x, hit.y), e.clientX, e.clientY, () => g.remove());
  }
}

export const GREY = 'var(--line)';

export interface HeatRow {
  id: string;
  /** Class of the colour step for each lap, or '' when there is nothing to show. */
  steps: string[];
  stops: number[];
}

/** Drivers down, laps across. Each row is one button that selects its driver. */
export const heat = (
  host: HTMLElement,
  rows: HeatRow[],
  laps: number,
  neutral: number[],
  tell: (id: string, lap: number) => string,
  pick: (id: string) => void,
) => {
  const flat = (cls: string) => shape('svg', { viewBox: `0 0 ${laps} 1`, preserveAspectRatio: 'none', class: cls, 'aria-hidden': 'true' });
  const cell = (lap: number) => `M${lap - 1},0h1v1h-1z`;
  host.classList.add('heat');
  host.replaceChildren();

  if (neutral.length) {
    const strip = make('div', 'heat-row neutral');
    const svg = flat('');
    svg.append(shape('path', { d: neutral.map(cell).join(''), class: 'sc' }));
    strip.append(make('span', 'heat-code', 'SC'), svg);
    strip.title = 'Safety car or virtual safety car';
    host.append(strip);
  }
  for (const row of rows) {
    const button = make('button', 'heat-row');
    button.type = 'button';
    button.dataset.id = row.id;
    const svg = flat('');
    const groups = new Map<string, string>();
    row.steps.forEach((step, i) => { if (step) groups.set(step, (groups.get(step) ?? '') + cell(i + 1)); });
    for (const [step, d] of groups) svg.append(shape('path', { d, class: step }));
    if (row.stops.length) svg.append(shape('path', { d: row.stops.map(cell).join(''), class: 'stop' }));
    button.append(make('span', 'heat-code', row.id), svg);
    button.addEventListener('click', () => pick(row.id));
    host.append(button);
  }
  const axis = make('div', 'heat-row heat-axis');
  const marks = make('span', 'heat-ticks');
  for (const v of lapTicks(laps)) {
    const t = make('span', '', String(v));
    t.style.left = `${((v - 0.5) / laps) * 100}%`;
    marks.append(t);
  }
  axis.append(make('span', 'heat-code', 'Lap'), marks);
  host.append(axis);

  const over = (e: PointerEvent) => {
    if (unmoved(e)) return;
    const button = (e.target as Element).closest<HTMLElement>('button.heat-row');
    const box = button?.querySelector('svg')?.getBoundingClientRect();
    if (!button || !box || e.clientX < box.left) return hideTip();
    const lap = Math.min(laps, Math.max(1, Math.ceil(((e.clientX - box.left) / box.width) * laps)));
    const text = tell(button.dataset.id!, lap);
    if (text) showTip(text, e.clientX, e.clientY); else hideTip();
  };
  host.onpointermove = over;
  host.onpointerdown = over;
  host.onpointerleave = leave;
};

export const markHeat = (host: Element, id: string) => {
  for (const b of host.querySelectorAll<HTMLElement>('button.heat-row')) b.setAttribute('aria-pressed', String(b.dataset.id === id));
};
