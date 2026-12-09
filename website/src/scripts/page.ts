// Page behaviour. The text and its math are rendered at build time, and this script adds the header (reading progress,
// the current section, the contents menu), the theme toggle, the copy buttons and the interactive figures.
import { initWidgets } from './widgets.js';

/* ---- Header: border once scrolled, reading progress, the current section, the contents -------------------------------- */
function wireHeader() {
  const header = document.getElementById('site-header')!;
  const progress = document.getElementById('progress')!;
  const current = document.getElementById('current-section')!;
  const menu = document.getElementById('toc-menu') as HTMLDetailsElement | null;
  const heads = [...document.querySelectorAll<HTMLElement>('.sec-head[id]')];
  const tocLinks = new Map([...document.querySelectorAll<HTMLAnchorElement>('[data-toc]')].map((a) => [a.dataset.toc!, a]));

  menu?.querySelectorAll('a').forEach((a) => a.addEventListener('click', () => { menu.open = false; }));
  document.addEventListener('click', (e) => { if (menu?.open && !menu.contains(e.target as Node)) menu.open = false; });

  let ticking = false;
  const onScroll = () => {
    ticking = false;
    header.classList.toggle('scrolled', scrollY > 80);
    const max = document.documentElement.scrollHeight - innerHeight;
    progress.style.width = `${max > 0 ? Math.min(100, (scrollY / max) * 100) : 0}%`;
    let active: HTMLElement | null = null;
    for (const h of heads) { if (h.getBoundingClientRect().top < 160) active = h; else break; }
    current.textContent = active ? tocLinks.get(active.id)?.textContent?.trim() ?? '' : '';
    tocLinks.forEach((a) => a.classList.remove('active'));
    if (active) tocLinks.get(active.id)?.classList.add('active');
  };
  addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  addEventListener('resize', onScroll);
  onScroll();
}

/* ---- Theme ------------------------------------------------------------------------------------------------------- */
function wireTheme() {
  const root = document.documentElement;
  document.getElementById('theme-toggle')?.addEventListener('click', () => {
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch {}
  });
}

/* ---- Copy buttons (BibTeX and the code tabs) -------------------------------------------------------------------- */
function wireCopy() {
  document.querySelectorAll<HTMLButtonElement>('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const target = btn.dataset.copy === 'code'
        ? document.querySelector<HTMLElement>("pre.code[role='tabpanel']:not([hidden])")
        : document.getElementById(btn.dataset.copy!);
      const label = btn.querySelector('span')!;
      try { await navigator.clipboard.writeText((target?.textContent ?? '').trim()); label.textContent = 'Copied'; }
      catch { label.textContent = 'Select and copy'; }
      setTimeout(() => { label.textContent = 'Copy'; }, 1800);
    });
  });
}

wireHeader();
wireTheme();
wireCopy();
initWidgets();
