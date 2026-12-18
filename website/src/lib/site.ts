// Everything about the project that the page shows outside its own text: title, authors, links, citation.
// Edit here, not in the components.

export const site = {
  short: 'LOCAL',
  title: 'LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization',
  // The title without the method name, shown under the wordmark.
  subtitle: 'Local-Curvature Advantage Logit Regression for Scalable Policy Optimization',
  description:
    'LOCAL profiles out the state-dependent logit offset in policy-mirror-descent targets, so policy fitting keeps the local Fisher geometry and its linearisation recovers the natural policy gradient.',
  ogDescription:
    'Softmax logits are fixed up to a per-state offset, and the way that offset is set changes the curvature of policy fitting. LOCAL solves for it in closed form.',
  // Shown under the title.
  dek: 'Adding one constant to all the logits of a state leaves a softmax policy unchanged, which means the logits of a mirror-descent update are determined up to a per-state offset. Under function approximation the way that offset is fixed changes the curvature of the fitting problem, while <span class="sc">Local</span> solves for the offset in closed form and regresses the logit changes that move the policy.',
  // equal: true marks equal contribution, the * of the paper's author list.
  authors: [
    { name: 'Yingxiao Huo', affiliations: [1], url: 'https://scholar.google.com/citations?user=Mqjy1pAAAAAJ&hl=en' },
    { name: 'Yihe Zhou', affiliations: [1], equal: true, url: 'https://scholar.google.com/citations?user=pR_1KMIAAAAJ&hl=zh-CN&oi=ao' },
    { name: 'Adrian Mircea Nenu', affiliations: [1], equal: true, url: 'https://scholar.google.com/citations?user=nrKouOEAAAAJ' },
    { name: 'Wendelin Böhmer', affiliations: [2], url: 'https://scholar.google.com/citations?user=wI5MV8IAAAAJ' },
    { name: 'Mingfei Sun', affiliations: [1], url: 'https://scholar.google.com/citations?user=2Uzgp5kAAAAJ&hl=en&oi=ao' },
  ],
  affiliations: ['University of Manchester, United Kingdom', 'Delft University of Technology, Netherlands'],
  labs: [
    { name: 'AgentLab', url: 'https://agent-lab.github.io/' },
    { name: 'Manchester Centre for AI Fundamentals', url: 'https://ai-fundamentals.github.io/' },
    { name: 'AI Hub in Generative Models', url: 'https://www.genai.ac.uk/' },
  ],
  arxiv: '2612.04462',
  // href: null shows the link as coming soon.
  links: [
    { label: 'Paper', note: 'PDF', href: 'https://arxiv.org/pdf/2612.04462', icon: 'paper', primary: true },
    { label: 'arXiv', note: '2612.04462', href: 'https://arxiv.org/abs/2612.04462', icon: 'external', title: 'The paper on arXiv' },
    { label: 'Markdown', href: 'static/paper/local-curvature-advantage-policy-optimization.md', icon: 'markdown', title: 'A plain-Markdown rendering of the paper, generated from its LaTeX source' },
    { label: 'BibTeX', href: '#bibtex', icon: 'quote' },
  ] as { label: string; note?: string; href: string | null; icon?: string; primary?: boolean; title?: string }[],
  code: 'https://github.com/agent-lab/local-curvature-advantage-policy-optimization',
  bibtex: `@inproceedings{huo2027local,
  title   = {{LOCAL}: Local-Curvature Advantage Logit Regression
             for Scalable Policy Optimization},
  author  = {Huo, Yingxiao and Zhou, Yihe and Nenu, Adrian Mircea
             and B{\\"o}hmer, Wendelin and Sun, Mingfei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2027}
}`,
};
