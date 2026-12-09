// TeX to KaTeX HTML, at build time. Content keeps MathJax-style delimiters, \( .. \) inline and \[ .. \] display, so the
// page text can be read and diffed as plain HTML. A full stop, comma or bracket right after inline math is kept on the
// same line as the math.
import katex from 'katex';

const failures = new Set<string>();

const unescape = (t: string) => t.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

export function math(t: string, display = false): string {
  const src = unescape(t).trim();
  try {
    return katex.renderToString(src, { displayMode: display, throwOnError: true, output: 'html', strict: 'ignore' });
  } catch (e) {
    if (!failures.has(src)) {
      failures.add(src);
      console.warn(`[math] KaTeX could not render: ${src}\n  ${(e as Error).message}`);
    }
    return `<code class="tex-error">${t}</code>`;
  }
}

/** Render all \( .. \) and \[ .. \] in an HTML string. */
export function tex(html: string): string {
  return html
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, t: string) => math(t, true))
    .replace(/\\\(([\s\S]+?)\\\)([.,;:)]+)?/g, (_, t: string, punct?: string) =>
      punct ? `<span class="nowrap">${math(t)}${punct}</span>` : math(t));
}
