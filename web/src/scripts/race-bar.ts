import { getPick, onPick, setPick } from './dom';

const root = document.documentElement;

/** The race's own bar: docks at the top, marks the section on screen, and drives the line round the track. */
class RaceBar extends HTMLElement {
  private undo: (() => void)[] = [];
  private links: HTMLAnchorElement[] = [];
  private parts: HTMLElement[] = [];
  private now = -1;
  private frame = 0;

  connectedCallback() {
    this.links = [...this.querySelectorAll<HTMLAnchorElement>('nav a')];
    this.parts = this.links.map((a) => document.getElementById(a.hash.slice(1))!);
    const select = this.querySelector('select')!;
    select.addEventListener('change', () => setPick(select.value));
    if (getPick()) select.value = getPick();
    const later = () => { this.frame ||= requestAnimationFrame(() => { this.frame = 0; this.read(); }); };
    addEventListener('scroll', later, { passive: true });
    addEventListener('resize', later);
    const size = new ResizeObserver(later);
    size.observe(document.body);
    this.undo.push(
      onPick((code) => { select.value = code; }),
      () => { removeEventListener('scroll', later); removeEventListener('resize', later); size.disconnect(); cancelAnimationFrame(this.frame); root.style.removeProperty('--lap'); delete root.dataset.rolling; },
    );
    this.read();
  }

  disconnectedCallback() { for (const stop of this.undo) stop(); this.undo = []; }

  private read() {
    const box = this.getBoundingClientRect();
    this.toggleAttribute('data-docked', box.top <= 0.5 && scrollY > 0);
    // One lap of the track is one trip down the page.
    const room = root.scrollHeight - innerHeight;
    const lap = room > 0 ? Math.min(1, Math.max(0, scrollY / room)) : 0;
    root.style.setProperty('--lap', lap.toFixed(4));
    root.toggleAttribute('data-rolling', lap > 0.002);
    for (const svg of document.querySelectorAll<SVGSVGElement>('.outline[data-trace]')) {
      const line = svg.querySelector<SVGPathElement>('.trace')!, car = svg.querySelector<SVGCircleElement>('.car')!;
      const p = line.getPointAtLength(lap * line.getTotalLength());
      car.setAttribute('cx', p.x.toFixed(1));
      car.setAttribute('cy', p.y.toFixed(1));
    }
    const edge = innerHeight * 0.4;
    const at = lap === 1 ? this.parts.length - 1 : this.parts.findLastIndex((p) => p.getBoundingClientRect().top <= edge);
    this.mark(at);
  }

  private mark(at: number) {
    const link = this.links[at], line = this.querySelector<HTMLElement>('.slide')!;
    line.style.setProperty('--w', String(link ? link.offsetWidth : 0));
    line.style.setProperty('--x', `${link ? link.offsetLeft : 0}px`);
    if (at === this.now) return;
    this.now = at;
    this.links.forEach((a, i) => { if (i === at) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
    const nav = link?.parentElement;
    if (nav && nav.scrollWidth > nav.clientWidth) nav.scrollTo({ left: link.offsetLeft - nav.clientWidth / 3, behavior: 'smooth' });
  }
}
customElements.define('race-bar', RaceBar);
