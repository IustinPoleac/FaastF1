import { load, make, shape } from './dom';

interface Entry { slug: string; year: number; name: string; path: string }
const root = document.documentElement;

/** The header: the calendar drawer behind "Races", and the theme button. */
class SiteBar extends HTMLElement {
  private year = 0;
  private races: Entry[] = [];
  private q = <T extends HTMLElement = HTMLElement>(sel: string) => this.querySelector<T>(sel)!;

  connectedCallback() {
    const picker = this.q<HTMLAnchorElement>('.picker');
    picker.setAttribute('role', 'button');
    picker.setAttribute('aria-expanded', 'false');
    picker.setAttribute('aria-controls', 'drawer');
    // Fetched as soon as somebody aims for it, so the drawer opens full.
    picker.addEventListener('pointerenter', () => void this.fill());
    picker.addEventListener('click', (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      void this.toggle(!this.open);
    });
    picker.addEventListener('keydown', (e) => { if (e.key === ' ') { e.preventDefault(); void this.toggle(!this.open); } });
    this.q('.veil').addEventListener('click', () => void this.toggle(false));
    this.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.open) { void this.toggle(false); picker.focus(); } });
    this.addEventListener('focusout', (e) => { if (this.open && e.relatedTarget instanceof Node && !this.contains(e.relatedTarget)) void this.toggle(false); });
    for (const b of this.querySelectorAll<HTMLButtonElement>('[data-year]')) b.addEventListener('click', () => this.show(Number(b.dataset.year)));
    this.theme();
  }

  get open() { return 'open' in this.dataset; }

  async toggle(open: boolean) {
    this.q('.picker').setAttribute('aria-expanded', String(open));
    if (!open) { delete this.dataset.open; return; }
    this.year = 0;
    this.dataset.open = '';
    await this.fill();
  }

  private async fill() {
    try {
      this.races = await load<Entry[]>(this.dataset.calendar!);
    } catch {
      location.href = this.dataset.races!;
      return;
    }
    const slug = this.here();
    if (!this.year) this.show(this.races.find((r) => r.slug === slug)?.year ?? Math.max(...this.races.map((r) => r.year)));
  }

  /** The race this page is about, if any. */
  private here() { return root.dataset.race ?? ''; }

  private show(year: number) {
    this.year = year;
    for (const b of this.querySelectorAll<HTMLButtonElement>('[data-year]')) b.setAttribute('aria-pressed', String(Number(b.dataset.year) === year));
    const slug = this.here();
    this.q('.drawer-tracks').replaceChildren(...this.races.filter((r) => r.year === year).map((r) => {
      const a = make('a');
      a.href = `${this.dataset.races}${r.slug}/`;
      a.dataset.morph = '';
      if (r.slug === slug) a.setAttribute('aria-current', 'page');
      const svg = shape('svg', { class: 'outline', viewBox: '0 0 100 75', 'aria-hidden': 'true' });
      svg.append(shape('path', { class: 'line', pathLength: 1, d: r.path }));
      a.append(svg, make('span', '', r.name));
      const li = make('li');
      li.append(a);
      return li;
    }));
  }

  private theme() {
    const button = this.q<HTMLButtonElement>('.theme');
    const system = matchMedia('(prefers-color-scheme: dark)');
    const dark = () => (root.dataset.theme ? root.dataset.theme === 'dark' : system.matches);
    const label = () => { button.title = dark() ? 'Use the light theme' : 'Use the dark theme'; button.setAttribute('aria-label', button.title); };
    button.hidden = false;
    button.addEventListener('click', () => {
      const next = dark() ? 'light' : 'dark';
      const change = () => {
        root.dataset.theme = next;
        // Back to following the device once the choice matches it.
        try { if ((next === 'dark') === system.matches) localStorage.removeItem('theme'); else localStorage.setItem('theme', next); } catch {}
        label();
      };
      if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return change();
      root.dataset.go = 'theme';
      void document.startViewTransition(change).finished.finally(() => { delete root.dataset.go; });
    });
    system.addEventListener('change', label);
    label();
  }
}
customElements.define('site-bar', SiteBar);

/** A table wider than the screen scrolls, and so does a long list. Then, and only then, the arrow keys must reach it too. */
const measure = () => {
  for (const box of document.querySelectorAll('.table-scroll, .passes')) {
    const scrolls = box.scrollWidth > box.clientWidth + 1 || box.scrollHeight > box.clientHeight + 1;
    for (const [k, v] of Object.entries({ tabindex: '0', ...(box.matches('ol') ? {} : { role: 'region' }), 'aria-label': box.querySelector('caption')?.textContent?.trim() || (box.matches('ol') ? 'Passes' : 'Table') })) {
      if (scrolls) box.setAttribute(k, v); else box.removeAttribute(k);
    }
  }
};
const size = new ResizeObserver(measure);
for (const box of document.querySelectorAll('.table-scroll, .passes')) size.observe(box);
