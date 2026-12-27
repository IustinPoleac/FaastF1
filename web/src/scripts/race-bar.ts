import { getPick, onPick, setPick } from './dom';

const root = document.documentElement;

/** The race's own bar: docks at the top, shows one part of the page at a time, and drives the line round the track. */
class RaceBar extends HTMLElement {
  private undo: (() => void)[] = [];
  private links: HTMLAnchorElement[] = [];
  private parts: HTMLElement[] = [];
  private frame = 0;

  connectedCallback() {
    this.links = [...this.querySelectorAll<HTMLAnchorElement>('nav a')];
    this.parts = this.links.map((a) => document.getElementById(a.hash.slice(1))!);
    this.links.forEach((a, i) => a.addEventListener('click', (e) => { e.preventDefault(); this.open(i); }));
    const then = document.querySelector<HTMLAnchorElement>('.then a')!;
    then.addEventListener('click', (e) => { e.preventDefault(); this.open(this.links.findIndex((a) => a.hash === then.hash)); });
    // Back and forward, a link from elsewhere, and text the browser found in a hidden part.
    const follow = () => this.show(Math.max(0, this.links.findIndex((a) => a.hash === location.hash)));
    const found = (e: Event) => this.show(this.parts.findIndex((p) => p.contains(e.target as Node)));
    addEventListener('popstate', follow);
    document.addEventListener('beforematch', found);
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
      () => { removeEventListener('popstate', follow); document.removeEventListener('beforematch', found); removeEventListener('scroll', later); removeEventListener('resize', later); size.disconnect(); cancelAnimationFrame(this.frame); root.style.removeProperty('--lap'); delete root.dataset.rolling; },
    );
    follow();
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
    this.mark();
  }

  /** A part the reader asked for. The address remembers it. */
  private open(at: number) {
    const { hash } = this.links[at];
    if (hash !== location.hash) history.pushState(null, '', hash);
    this.show(at);
    // Far down in the last part: back up to where this one starts, just under the bar.
    const nav = this.links[at].parentElement!;
    const top = document.querySelector('.parts')!.getBoundingClientRect().top + scrollY - nav.offsetHeight - 24;
    if (scrollY > top) scrollTo({ top, behavior: 'instant' });
    this.parts[at].tabIndex = -1;
    this.parts[at].focus({ preventScroll: true });
  }

  private show(at: number) {
    // 'until-found' keeps the text searchable; browsers that do not know it simply hide the part.
    this.parts.forEach((p, i) => { if (i === at) p.hidden = false; else if (!p.hidden) Object.assign(p, { hidden: 'until-found' }); });
    this.links.forEach((a, i) => { if (i === at) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
    const next = this.links[at + 1], then = document.querySelector<HTMLElement>('.then')!, nav = this.links[at].parentElement!;
    then.hidden = !next;
    if (next) { then.firstElementChild!.textContent = `Next: ${next.textContent!.toLowerCase()}`; (then.firstElementChild as HTMLAnchorElement).hash = next.hash; }
    if (nav.scrollWidth > nav.clientWidth) nav.scrollTo({ left: this.links[at].offsetLeft - nav.clientWidth / 3, behavior: 'smooth' });
    this.mark();
    document.dispatchEvent(new Event('part'));
  }

  private mark() {
    const link = this.querySelector<HTMLElement>('nav [aria-current]')!, line = this.querySelector<HTMLElement>('.slide')!;
    line.style.setProperty('--w', String(link.offsetWidth));
    line.style.setProperty('--x', `${link.offsetLeft}px`);
  }
}
customElements.define('race-bar', RaceBar);
