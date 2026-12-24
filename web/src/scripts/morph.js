/* Runs in <head>, before the page is drawn. The track you select is the track that grows into the next page. */
(() => {
  const root = document.documentElement;
  const named = [];
  const name = (el, value) => { el.style.viewTransitionName = value; named.push(el); };
  const inView = (el) => { const r = el.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };
  // Anything scrolled out of view would fly in from far away: leave it out.
  const drop = () => { for (const el of document.querySelectorAll('site-bar, .map')) if (!named.includes(el) && !inView(el)) name(el, 'none'); };
  const clear = () => { for (const el of named.splice(0)) el.style.viewTransitionName = ''; };

  addEventListener('click', (e) => {
    const link = e.target instanceof Element && e.target.closest('a[href]');
    if (!link || e.metaKey || e.ctrlKey || e.shiftKey) return;
    clear();
    const track = 'morph' in link.dataset ? link.querySelector('.outline') : null;
    if (track) {
      for (const el of document.querySelectorAll('.map')) name(el, 'none');
      name(track, 'track');
    }
    try { sessionStorage.setItem('go', JSON.stringify({ to: link.pathname, go: link.dataset.go ?? '', morph: !!track })); } catch {}
  }, true);

  addEventListener('pageswap', (e) => { if (e.viewTransition) drop(); });

  addEventListener('pagereveal', (e) => {
    if (!e.viewTransition) return;
    let plan = {};
    try { plan = JSON.parse(sessionStorage.getItem('go')) ?? {}; sessionStorage.removeItem('go'); } catch {}
    const from = window.navigation?.activation;
    clear();
    if (from?.navigationType === 'traverse' && from.from?.url) {
      // Going back: the track returns to the place it was picked from.
      const path = new URL(from.from.url).pathname;
      const track = [...document.querySelectorAll(`main a[data-morph][href="${path}"] .outline`)].find(inView);
      if (track) {
        for (const el of document.querySelectorAll('.map')) name(el, 'none');
        name(track, 'track');
      }
      root.dataset.morph = '';
    } else if (plan.to === location.pathname) {
      if (plan.go) root.dataset.go = plan.go;
      if (plan.morph) root.dataset.morph = '';
    }
    drop();
    e.viewTransition.ready.catch(() => {});  // skipped, for example when the tab is hidden
    e.viewTransition.finished.finally(() => { delete root.dataset.go; clear(); });
  });
})();
