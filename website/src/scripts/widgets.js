// The interactive figures and charts. The page text and its math are rendered at build time, and this script draws
// the two worked-example figures (from src/lib/example.js) and the result charts (from src/lib/paper-data.js).
import { P, A, ETA, residual, rules, offsetSetup } from '../lib/example.js';
import { T1, METRIC, T2, T2_COLS, pairedDiffs, ABL } from '../lib/paper-data.js';

/* ───────────────────────── helpers ───────────────────────── */
const NS = 'http://www.w3.org/2000/svg';
const $ = (s, r) => (r || document).querySelector(s);
const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const svg = (tag, attrs, parent, text) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
};
const MINUS = '−';
const fix = (x, d) => (Math.abs(x) < 5e-10 ? 0 : x).toFixed(d).replace('-', MINUS);
const signed = (x, d) => (x > 5e-10 ? '+' : x < -5e-10 ? MINUS : '') + Math.abs(x).toFixed(d);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const onResize = (host, fn) => {
  let w = 0;
  const run = () => { const nw = host.clientWidth; if (nw && nw !== w) { w = nw; fn(nw); } };
  if (window.ResizeObserver) new ResizeObserver(run).observe(host);
  else window.addEventListener('resize', run);
  run();
};

/* one shared tooltip, value first and label after */
const tip = $('#tip');
function showTip(at, strong, sub) {
  tip.textContent = '';
  tip.appendChild(el('strong', null, strong));
  if (sub) tip.appendChild(el('span', null, sub));
  tip.hidden = false;
  const x = at.clientX != null ? at.clientX : at.left + at.width / 2;
  const y = at.clientY != null ? at.clientY : at.top;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let left = x + 14, top = y - h - 12;
  if (left + w > window.innerWidth - 8) left = x - w - 14;
  if (left < 8) left = 8;
  if (top < 8) top = y + 18;
  tip.style.left = left + 'px';
  tip.style.top = top + 'px';
}
const hideTip = () => { tip.hidden = true; };
function attachTip(node, strong, sub) {
  node.addEventListener('pointermove', (e) => showTip(e, strong(), sub && sub()));
  node.addEventListener('pointerleave', hideTip);
  node.addEventListener('focus', () => showTip(node.getBoundingClientRect(), strong(), sub && sub()));
  node.addEventListener('blur', hideTip);
}

/* ───────────────────────── the offset widget ───────────────────────── */
function offsetWidget() {
  const host = $('#ow-plot');
  if (!host) return;
  const { zOld, zFit, cStar, fisher, q, split } = offsetSetup();
  const slider = $('#ow-c'), out = $('#ow-c-out');
  const segP = $('#ow-seg-policy'), segO = $('#ow-seg-offset'), segbar = $('#ow-segbar');
  let c = parseFloat(slider.value), parts = null, anim = 0;

  function draw(W) {
    const narrow = W < 430;
    const H = narrow ? 252 : 290;
    const RW = narrow ? 100 : 138, GAP = narrow ? 30 : 70;
    const x0 = 30, x1 = W - RW - GAP, yT = 30, yB = H - 58;
    const y = (v) => yB - (v + 3) / 9 * (yB - yT);               // logit domain [-3, 6]
    host.textContent = '';
    const s = svg('svg', { class: 'chart', viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
      'aria-label': 'Fitted and target logits for three actions, and the target policy they produce.' }, host);

    [-2, 0, 2, 4, 6].forEach((t) => {
      svg('line', { class: 'grid', x1: x0, x2: x1, y1: y(t), y2: y(t) }, s);
      svg('text', { x: x0 - 6, y: y(t) + 4, 'text-anchor': 'end' }, s, fix(t, 0));
    });
    svg('text', { x: 0, y: 12 }, s, 'logit');
    svg('text', { x: 0, y: yB + 17 }, s, narrow ? 'π' : 'π old');

    const colX = (i) => x0 + (x1 - x0) * (0.2 + 0.3 * i);
    parts = { target: [], link: [], y };
    P.forEach((p, i) => {
      const x = colX(i);
      svg('text', { class: 't-ink', x, y: 12, 'text-anchor': 'middle' }, s, narrow ? 'a' + (i + 1) : 'action ' + (i + 1));
      svg('text', { x, y: yB + 17, 'text-anchor': 'middle' }, s, p.toFixed(2));
      parts.link.push(svg('line', { class: 'l-neutral', x1: x, x2: x, y1: y(zFit[i]), y2: y(zFit[i]), 'stroke-width': 2 }, s));
      parts.target.push(svg('circle', { class: 'm-target', cx: x, cy: 0, r: 6.5 }, s));
      svg('circle', { class: 'm-ink ring', cx: x, cy: y(zFit[i]), r: 6 }, s);
    });

    // legend under the plot
    const ly = H - 12;
    svg('circle', { class: 'm-ink', cx: x0 + 5, cy: ly - 4, r: 5 }, s);
    svg('text', { class: 't-ink2', x: x0 + 16, y: ly }, s, 'fitted');
    svg('circle', { class: 'm-target', cx: x0 + 78, cy: ly - 4, r: 5 }, s);
    svg('text', { class: 't-ink2', x: x0 + 89, y: ly }, s, narrow ? 'target' : 'target, moves with c');

    // the softmax arrow
    const ax0 = x1 + 8, ax1 = W - RW - 8, ay = (yT + yB) / 2;
    svg('line', { class: 'l-ink', x1: ax0, x2: ax1, y1: ay, y2: ay, 'stroke-width': 1.5 }, s);
    svg('path', { d: `M${ax1 - 6} ${ay - 4.5}L${ax1} ${ay}L${ax1 - 6} ${ay + 4.5}`, fill: 'none', class: 'l-ink', 'stroke-width': 1.5 }, s);
    if (!narrow) svg('text', { x: (ax0 + ax1) / 2, y: ay - 9, 'text-anchor': 'middle' }, s, 'softmax');

    // the target policy, which does not depend on c
    const bx0 = W - RW, bw = narrow ? 20 : 24, pitch = (RW - bw) / 2;
    svg('text', { class: 't-ink', x: bx0 + RW / 2, y: 12, 'text-anchor': 'middle' }, s, 'target policy');
    svg('text', { x: bx0 + RW / 2, y: 27, 'text-anchor': 'middle' }, s, 'the same for all c');
    svg('line', { class: 'axis', x1: bx0 - 4, x2: W, y1: yB, y2: yB }, s);
    q.forEach((v, i) => {
      const x = bx0 + i * pitch, h = Math.max(2, v * (yB - yT - 30));
      svg('path', { class: 'm-accent', d: `M${x} ${yB}V${yB - h + 4}a4 4 0 0 1 4 -4h${bw - 8}a4 4 0 0 1 4 4V${yB}Z` }, s);
      svg('text', { class: 't-ink', x: x + bw / 2, y: yB - h - 6, 'text-anchor': 'middle' }, s, (v * 100).toFixed(1) + '%');
      svg('text', { x: x + bw / 2, y: yB + 17, 'text-anchor': 'middle' }, s, 'a' + (i + 1));
    });
    update();
  }

  function update() {
    if (!parts) return;
    P.forEach((p, i) => {
      const yt = parts.y(zOld[i] + ETA * A[i] + c);
      parts.target[i].setAttribute('cy', yt);
      parts.link[i].setAttribute('y2', yt);
    });
    const { offset } = split(c), total = fisher + offset;
    const sp = fisher / total, so = offset / total;
    out.textContent = fix(c, 2);
    $('#ow-policy').textContent = fisher.toFixed(4);
    $('#ow-offset').textContent = offset.toFixed(4);
    $('#ow-total').textContent = total.toFixed(4);
    segP.style.flex = `${sp} 1 0%`;
    segO.style.flex = `${so} 1 0%`;
    segO.dataset.empty = so < 0.002 ? 'true' : 'false';
    const bw = segbar.clientWidth || 300;
    segP.textContent = sp * bw > 46 ? Math.round(sp * 100) + '%' : '';
    segO.textContent = so * bw > 46 ? Math.round(so * 100) + '%' : '';
    segbar.setAttribute('aria-label',
      `Share of the squared error. ${Math.round(sp * 100)}% measures the policy and ${Math.round(so * 100)}% measures the offset alone.`);
  }

  function setC(v) { c = clamp(v, parseFloat(slider.min), parseFloat(slider.max)); slider.value = c; update(); }
  function glideTo(target) {
    cancelAnimationFrame(anim);
    if (reduceMotion) { setC(target); return; }
    const from = c, t0 = performance.now(), dur = 650;
    const step = (now) => {
      const u = clamp((now - t0) / dur, 0, 1), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      setC(from + (target - from) * e);
      if (u < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }
  slider.addEventListener('input', () => { cancelAnimationFrame(anim); c = parseFloat(slider.value); update(); });
  $('#ow-snap').addEventListener('click', () => glideTo(cStar));
  $('#ow-reset').addEventListener('click', () => glideTo(0));
  onResize(host, draw);
}

/* ───────────────────────── Example 1 ───────────────────────── */
function exampleWidget() {
  const host = $('#ex-plot');
  if (!host) return;
  const slider = $('#ex-v'), out = $('#ex-v-out'), tbody = $('#ex-table tbody');
  let V = parseFloat(slider.value), W = 0;

  function table(rs) {
    tbody.textContent = '';
    rs.forEach((r) => {
      const tr = el('tr', r.key === 'local' ? 'is-local' : '');
      const td = el('td');
      td.appendChild(el('span', 'mk' + (r.mark === 'accent' ? ' mk-accent' : r.mark === 'hollow' ? ' mk-hollow' : '')));
      td.appendChild(el('span', null, r.name));
      tr.appendChild(td);
      tr.appendChild(el('td', null, fix(r.alpha, 3)));
      tr.appendChild(el('td', null, fix(r.res, 4)));
      tbody.appendChild(tr);
    });
  }

  function draw(width) {
    W = width || W;
    const rs = rules(V);
    table(rs);
    out.textContent = fix(V, 2);
    const m = { l: 40, r: 12, t: 62, b: 44 };
    const xd = [-1, 3.75], yd = [0, 1.1];
    const x = (a) => m.l + (a - xd[0]) / (xd[1] - xd[0]) * (W - m.l - m.r);
    // Direct labels are flags on poles above the plot. Each flag gets a row and a side (left or right of its pole),
    // and the layout with no overlap, no pole crossing a flag, and the fewest rows is chosen by enumeration.
    const lab = rs.map((r) => ({ r, cx: x(r.alpha), text: r.short + ' ' + fix(r.res, 4) })).sort((a, b) => a.cx - b.cx);
    lab.forEach((L) => { L.w = L.text.length * 7.3; });
    const n = lab.length, opts = 2 * n;
    let best = null;
    for (let code = 0; code < Math.pow(opts, n); code++) {
      let c = code, cost = 0, top = 0;
      const boxes = lab.map((L) => {
        const o = c % opts; c = Math.floor(c / opts);
        const row = o % n, right = o >= n;
        top = Math.max(top, row);
        cost += row;
        return { row, right, x0: right ? L.cx + 3 : L.cx - 5 - L.w, x1: right ? L.cx + 5 + L.w : L.cx - 3 };
      });
      cost += top * 10;
      for (let i = 0; i < n; i++) {
        const bi = boxes[i];
        if (bi.x0 < 2 || bi.x1 > W - 2) cost += 1000;
        for (let j = 0; j < n; j++) {
          if (i === j) continue;
          const bj = boxes[j];
          if (j > i && bi.row === bj.row && bi.x0 < bj.x1 + 8 && bj.x0 < bi.x1 + 8) cost += 1000;   // flags overlap
          if (bj.row > bi.row && lab[i].cx > bj.x0 - 4 && lab[i].cx < bj.x1 + 4) cost += 1000;      // a pole crosses a flag
        }
      }
      if (!best || cost < best.cost) best = { cost, boxes };
    }
    lab.forEach((L, i) => { Object.assign(L, best.boxes[i]); L.ly = 14 + L.row * 17; });
    m.t = 28 + (Math.max(...lab.map((L) => L.row)) + 1) * 17;
    const H = clamp(Math.round(W * 0.62), 250, 320) + m.t;
    const y = (v) => H - m.b - (v - yd[0]) / (yd[1] - yd[0]) * (H - m.t - m.b);
    host.textContent = '';
    const s = svg('svg', { class: 'chart', viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
      'aria-label': 'Fisher residual as a function of alpha, with the value each offset rule selects marked. The table beside the chart lists the same values.' }, host);

    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      svg('line', { class: t === 0 ? 'axis' : 'grid', x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, s);
      svg('text', { x: m.l - 7, y: y(t) + 4, 'text-anchor': 'end' }, s, t === 0 ? '0' : t.toFixed(2));
    });
    [-1, 0, 1, 2, 3].forEach((t) => {
      svg('line', { class: 'axis', x1: x(t), x2: x(t), y1: y(0), y2: y(0) + 5 }, s);
      svg('text', { x: x(t), y: y(0) + 19, 'text-anchor': 'middle' }, s, fix(t, 0));
    });
    svg('text', { class: 't-ink2', x: m.l, y: H - 6 }, s, 'α, the change in the first logit');

    let d = '';
    for (let i = 0; i <= 140; i++) {
      const a = xd[0] + (xd[1] - xd[0]) * i / 140;
      d += (i ? 'L' : 'M') + x(a).toFixed(1) + ' ' + y(Math.min(residual(a), yd[1] + 0.2)).toFixed(1);
    }
    const clip = svg('clipPath', { id: 'ex-clip' }, s);
    svg('rect', { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 6 }, clip);
    svg('path', { class: 'curve', d, 'clip-path': 'url(#ex-clip)' }, s);

    lab.forEach((L) => {
      svg('line', { class: 'leader', x1: L.cx, x2: L.cx, y1: L.ly - 10, y2: y(L.r.res) - 10 }, s);
      svg('text', { class: L.r.key === 'local' ? 't-strong' : 't-ink2', x: L.right ? L.cx + 5 : L.cx - 5, y: L.ly,
        'text-anchor': L.right ? 'start' : 'end' }, s, L.text);
    });
    rs.slice().reverse().forEach((r) => {
      const cls = r.mark === 'accent' ? 'm-accent ring' : r.mark === 'hollow' ? 'm-hollow' : 'm-neutral ring';
      svg('circle', { class: cls, cx: x(r.alpha), cy: y(r.res), r: r.mark === 'hollow' ? 5.5 : 6.5 }, s);
    });

    // crosshair, which reads the residual at the alpha under the pointer
    const cross = svg('g', { visibility: 'hidden' }, s);
    const cl = svg('line', { class: 'cross', y1: m.t - 6, y2: y(0) }, cross);
    const cd = svg('circle', { class: 'm-ink ring', r: 4.5 }, cross);
    const hit = svg('rect', { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 6, fill: 'transparent' }, s);
    hit.addEventListener('pointermove', (e) => {
      const box = s.getBoundingClientRect();
      const a = clamp(xd[0] + (e.clientX - box.left - m.l) / (W - m.l - m.r) * (xd[1] - xd[0]), xd[0], xd[1]);
      const v = residual(a);
      cl.setAttribute('x1', x(a)); cl.setAttribute('x2', x(a));
      cd.setAttribute('cx', x(a)); cd.setAttribute('cy', y(Math.min(v, yd[1])));
      cross.setAttribute('visibility', 'visible');
      showTip(e, 'residual ' + fix(v, 4), 'α = ' + fix(a, 2));
    });
    hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
  }

  slider.addEventListener('input', () => { V = parseFloat(slider.value); draw(); });
  onResize(host, draw);
}

/* ───────────────────────── horizontal bars ───────────────────────── */
// rows: [{ label | group (HTML), value, err, local, tone2, text, errText, tip: [strong, sub] }]
function hbar(host, opts) {
  const state = { nodes: [] };
  host.style.setProperty('--label-w', opts.labelW + 'px');
  function build(rows) {
    host.textContent = '';
    state.nodes = rows.map((r) => {
      if (r.group) {
        const g = el('div', 'hbar-group');
        g.innerHTML = r.group;
        host.appendChild(g);
        return null;
      }
      const row = el('div', 'hbar-row' + (r.local ? ' is-local' : '') + (r.tone2 ? ' tone-2' : ''));
      row.tabIndex = 0;
      row.setAttribute('role', 'img');
      const track = el('div', 'hbar-track');
      const n = { row, track, base: el('div', 'hbar-base'), bar: el('div', 'hbar-bar'), err: el('div', 'hbar-err'), val: el('div', 'hbar-val'), cur: r };
      track.append(n.bar, n.err, n.base, n.val);
      row.append(el('div', 'hbar-label', r.label), track);
      attachTip(row, () => n.cur.tip[0], () => n.cur.tip[1]);
      host.appendChild(row);
      return n;
    });
  }
  function set(rows, dom) {
    if (state.nodes.length !== rows.length) build(rows);
    const span = dom[1] - dom[0], pct = (v) => (v - dom[0]) / span * 100, zero = pct(0);
    rows.forEach((r, i) => {
      const n = state.nodes[i];
      if (!n) return;
      n.cur = r;
      n.row.setAttribute('aria-label', r.tip[0] + '. ' + r.tip[1]);
      n.base.style.left = zero + '%';
      const w = Math.abs(r.value) / span * 100;
      n.bar.classList.toggle('neg', r.value < 0);
      n.bar.style.left = (r.value < 0 ? zero - w : zero) + '%';
      n.bar.style.width = w + '%';
      if (r.err != null) {
        n.err.style.display = '';
        n.err.style.left = pct(r.value - r.err) + '%';
        n.err.style.width = (2 * r.err / span * 100) + '%';
      } else n.err.style.display = 'none';
      n.val.textContent = '';
      n.val.appendChild(document.createTextNode(r.text));
      if (r.errText) n.val.appendChild(el('small', null, r.errText));
      if (r.value < 0) { n.val.style.left = ''; n.val.style.right = `calc(${100 - (zero - w)}% + 7px)`; }
      else { n.val.style.right = ''; n.val.style.left = `calc(${pct(r.value + (r.err || 0))}% + 7px)`; }
    });
  }
  return { set };
}

function table1Chart() {
  const card = $('#t1-card');
  if (!card) return;
  const charts = { atari: hbar($('#t1-atari'), { labelW: 54 }), procgen: hbar($('#t1-procgen'), { labelW: 54 }) };
  const titles = { atari: 'Atari human-normalised score', procgen: 'Procgen normalised score' };
  function show(metric) {
    const M = METRIC[metric];
    ['atari', 'procgen'].forEach((dom) => {
      const data = T1[dom][metric];
      const host = $('#t1-' + dom);
      const trackW = Math.max(80, host.clientWidth - 54 - 10);
      const tight = trackW < 215;
      const rows = T1.order.map((name) => ({
        label: name, value: data[name][0], err: data[name][1], local: name === 'LOCAL',
        text: data[name][0].toFixed(2), errText: tight ? '' : '±' + data[name][1].toFixed(2),
        tip: [data[name][0].toFixed(2) + ' ± ' + data[name][1].toFixed(2), `${name}, ${titles[dom]}, ${M.name} (± ${M.err})`],
      }));
      const top = Math.max(...rows.map((r) => r.value + r.err));
      const room = (tight ? 60 : 112) / trackW;                        // room right of the track for the value
      const lo = Math.min(0, ...rows.map((r) => r.value - r.err));     // a whisker may reach below zero
      charts[dom].set(rows, [lo, lo + (top - lo) / Math.max(0.3, 1 - room)]);
    });
    $('#t1-note').textContent = M.note;
  }
  $$('input[name="t1-metric"]').forEach((r) => r.addEventListener('change', () => r.checked && show(r.value)));
  onResize(card, () => show(($('input[name="t1-metric"]:checked') || { value: 'iqm' }).value));

  const t = $('#t1-table');
  const head = el('tr');
  ['Algorithm', 'Atari IQM', 'Atari mean', 'Atari median', 'Procgen IQM', 'Procgen mean', 'Procgen median'].forEach((h) => head.appendChild(el('th', null, h)));
  const thead = el('thead'); thead.appendChild(head); t.appendChild(thead);
  const tb = el('tbody');
  T1.order.forEach((name) => {
    const tr = el('tr', name === 'LOCAL' ? 'is-local' : '');
    tr.appendChild(el('td', null, name));
    ['atari', 'procgen'].forEach((dom) => ['iqm', 'mean', 'median'].forEach((mt) => {
      const v = T1[dom][mt][name];
      const td = el('td', null, v[0].toFixed(2) + ' ');
      td.appendChild(el('small', null, '±' + v[1].toFixed(2)));
      tr.appendChild(td);
    }));
    tb.appendChild(tr);
  });
  t.appendChild(tb);
}

/* ───────────────────────── RLVR, LOCAL minus its baseline ───────────────────────── */
function rlvrChart() {
  const host = $('#rlvr-bars');
  if (!host) return;
  const COL = { math: 6, general: 7 };
  const NAME = { math: 'Math Avg.', general: 'General Avg.' };
  const chart = hbar(host, { labelW: 76 });
  const pm = (x) => x[0].toFixed(2) + (x[1] != null ? ' ± ' + x[1].toFixed(2) : '');
  function show(metric) {
    const diffs = pairedDiffs(COL[metric]);
    const rows = [];
    [...new Set(diffs.map((r) => r.model))].forEach((model) => {
      rows.push({ group: model });
      diffs.filter((r) => r.model === model).forEach((r) => rows.push({
        label: 'vs ' + r.adv, value: r.d, local: true, tone2: false,
        text: signed(r.d, 2),
        tip: [signed(r.d, 2) + ' points', `${model}, ${NAME[metric]}. LOCAL ${pm(r.local)} against ${r.adv} ${pm(r.base)} with the same advantages`],
      }));
    });
    const trackW = Math.max(80, host.clientWidth - 76 - 10);
    const vals = diffs.map((r) => r.d);
    const lo0 = Math.min(0, ...vals), hi0 = Math.max(...vals), span0 = hi0 - lo0;
    const pad = span0 * 64 / Math.max(60, trackW - 128);             // room for the value labels on both sides
    chart.set(rows, [lo0 - (lo0 < 0 ? pad : 0), hi0 + pad]);
    $('#rlvr-note').textContent = `${NAME[metric]} of LOCAL minus that of its baseline, from the three-seed means in Table 2 of the paper. ` +
      (metric === 'math'
        ? 'Average@8 over MATH-500, MATH-Hard, GSM8K, GSM-P1, GSM-P2 and AMC23.'
        : 'The mean over GPQA, MMLU-Pro and HotpotQA, where the HotpotQA score is the mean of EM and F1.') +
      ' Hover a bar to read both means with their seed standard deviations.';
  }
  $$('input[name="rlvr-metric"]').forEach((r) => r.addEventListener('change', () => r.checked && show(r.value)));
  onResize(host, () => show(($('input[name="rlvr-metric"]:checked') || { value: 'math' }).value));

  // the differences as a table
  const t = $('#rlvr-table');
  const thead = el('thead'), hr = el('tr');
  ['Model', 'Advantages', 'Math Avg., baseline', 'Math Avg., LOCAL', 'Difference', 'General Avg., baseline', 'General Avg., LOCAL', 'Difference']
    .forEach((h, i) => hr.appendChild(el('th', i === 1 ? 'l' : '', h)));
  thead.appendChild(hr); t.appendChild(thead);
  const tb = el('tbody');
  const math = pairedDiffs(6), gen = pairedDiffs(7);
  math.forEach((r, i) => {
    const tr = el('tr');
    [r.model, r.adv, pm(r.base), pm(r.local), signed(r.d, 2), pm(gen[i].base), pm(gen[i].local), signed(gen[i].d, 2)]
      .forEach((v, j) => tr.appendChild(el('td', j === 1 ? 'l' : j === 4 || j === 7 ? 'strong' : '', v)));
    tb.appendChild(tr);
  });
  t.appendChild(tb);

  // the full Table 2
  const t2 = $('#t2-table');
  const th2 = el('thead'), hr2 = el('tr');
  ['Model', 'Adv.', 'Method'].concat(T2_COLS).forEach((h, i) => hr2.appendChild(el('th', i === 1 || i === 2 ? 'l' : '', h)));
  th2.appendChild(hr2); t2.appendChild(th2);
  const tb2 = el('tbody');
  T2.forEach((r) => {
    const tr = el('tr', r.method === 'Base' ? 'sep' : '');
    tr.appendChild(el('td', null, r.method === 'Base' ? r.model : ''));
    tr.appendChild(el('td', 'l', r.method === 'Base' ? '' : r.adv));
    tr.appendChild(el('td', r.method === 'LOCAL' ? 'l strong' : 'l', r.method === 'Base' ? 'Base model' : r.method));
    r.v.forEach((v, i) => {
      const td = el('td', null, v.toFixed(2));
      if (r.sd[i] != null) { td.appendChild(document.createTextNode(' ')); td.appendChild(el('small', null, '±' + r.sd[i].toFixed(2))); }
      tr.appendChild(td);
    });
    tb2.appendChild(tr);
  });
  t2.appendChild(tb2);
}

/* ───────────────────────── the offset ablation ───────────────────────── */
function ablationChart() {
  const host = $('#abl-bars');
  if (!host) return;
  const chart = hbar(host, { labelW: 86 });
  const rows = [];
  ABL.forEach((g) => {
    rows.push({ group: `<i>η</i> = ${g.eta}` });
    [['zero', 'Zero offset', false], ['uniform', 'Uniform', true], ['local', 'Profiled', false]].forEach(([k, label, tone2]) => {
      rows.push({
        label, value: g[k], local: k === 'local', tone2,
        text: signed(g[k], 1) + '%',
        tip: [signed(g[k], 1) + '% over the base model', `${label === 'Uniform' ? 'Uniform centring' : label === 'Profiled' ? 'Profiled offset (LOCAL)' : label}, η = ${g.eta}`],
      });
    });
  });
  const render = () => {
    // pad the domain so the value labels fit on both sides of the track
    const trackW = Math.max(80, host.clientWidth - 86 - 10);
    const unit = 65.7 / Math.max(40, trackW - 104);
    chart.set(rows, [-59.3 - 56 * unit, 6.4 + 48 * unit]);
  };
  onResize(host, render);

  const t = $('#abl-table');
  const thead = el('thead'), hr = el('tr');
  ['Step size η', 'Zero offset', 'Uniform centring', 'Profiled offset (LOCAL)'].forEach((h) => hr.appendChild(el('th', null, h)));
  thead.appendChild(hr); t.appendChild(thead);
  const tb = el('tbody');
  ABL.forEach((g) => {
    const tr = el('tr');
    [g.eta, signed(g.zero, 1) + '%', signed(g.uniform, 1) + '%', signed(g.local, 1) + '%'].forEach((v) => tr.appendChild(el('td', null, v)));
    tb.appendChild(tr);
  });
  t.appendChild(tb);
}

/* ───────────────────────── code tabs ───────────────────────── */
function codeBlocks() {
  // dim comments and docstrings, tint a few keywords
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  $$("pre.code[role='tabpanel'] code").forEach((code) => {
    let inDoc = false;
    code.innerHTML = code.textContent.split('\n').map((line) => {
      const q = (line.match(/"""/g) || []).length;
      if (inDoc || q) {
        if (q === 1) inDoc = !inDoc;
        return `<span class="c">${esc(line)}</span>`;
      }
      const i = line.indexOf('#');
      const head = esc(i < 0 ? line : line.slice(0, i)).replace(/\b(import|def|return)\b/g, '<span class="k">$1</span>');
      return head + (i < 0 ? '' : `<span class="c">${esc(line.slice(i))}</span>`);
    }).join('\n');
  });

  const tabs = $$(".tabs [role='tab']");
  const select = (tab) => {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      $('#' + t.getAttribute('aria-controls')).hidden = !on;
    });
  };
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const n = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
      select(n); n.focus();
    });
  });
}

export function initWidgets() {
  const safe = (fn) => { try { fn(); } catch (err) { console.error(err); } };
  [offsetWidget, exampleWidget, table1Chart, rlvrChart, ablationChart, codeBlocks].forEach(safe);
}
