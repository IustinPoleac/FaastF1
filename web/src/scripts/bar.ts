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
    // On the whole page: in Safari a clicked button does not take the focus, so the key would miss the menu.
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.open) { void this.toggle(false); picker.focus(); } });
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
    // The browser's own bar takes the colour of the page, also when the reader's choice differs from the device.
    const tint = () => { if (root.dataset.theme) for (const m of document.querySelectorAll<HTMLMetaElement>('meta[name=theme-color]')) m.content = dark() ? '#0b0b0e' : '#e6ecf0'; };
    const label = () => { button.title = dark() ? 'Use the light theme' : 'Use the dark theme'; button.setAttribute('aria-label', button.title); };
    button.hidden = false;
    button.addEventListener('click', () => {
      const next = dark() ? 'light' : 'dark';
      const change = () => {
        root.dataset.theme = next;
        // Back to following the device once the choice matches it.
        try { if ((next === 'dark') === system.matches) localStorage.removeItem('theme'); else localStorage.setItem('theme', next); } catch {}
        tint();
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

/** Safari shows the pressed state of a button only on a page that listens for touches. */
addEventListener('touchstart', () => {}, { passive: true });

/**
 * Tables, lists and the tabs of a race can be larger than their place. Then, and only then, the edge fades to show
 * there is more, and the arrow keys reach what is not made of links already.
 */
const BOXES = '.table-scroll, .passes, race-bar nav';
const measure = (box: Element) => {
  const right = box.scrollWidth - box.clientWidth - box.scrollLeft, below = box.scrollHeight - box.clientHeight - box.scrollTop;
  const wide = box.scrollWidth > box.clientWidth + 1, tall = box.matches('.passes') && box.scrollHeight > box.clientHeight + 1;
  const more = wide && right > 1 ? 'right' : tall && below > 1 ? 'below' : '';
  if (more) box.setAttribute('data-more', more); else box.removeAttribute('data-more');
  if (box.matches('nav')) return;
  const list = box.matches('ol');
  for (const [k, v] of Object.entries({ tabindex: '0', ...(list ? {} : { role: 'region' }), 'aria-label': box.querySelector('caption')?.textContent?.trim() || (list ? 'Passes' : 'Table') })) {
    if (wide || tall) box.setAttribute(k, v); else box.removeAttribute(k);
  }
};
const size = new ResizeObserver((all) => { for (const { target } of all) measure(target); });
const content = new MutationObserver((all) => { for (const box of new Set(all.map((m) => m.target as Element))) measure(box); });
for (const box of document.querySelectorAll(BOXES)) {
  size.observe(box);
  if (box.matches('.passes')) content.observe(box, { childList: true });
  box.addEventListener('scroll', () => measure(box), { passive: true });
}
