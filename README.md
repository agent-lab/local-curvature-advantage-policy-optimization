# LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

Softmax logits are determined up to a per-state offset, and under function approximation the way that offset is fixed changes the curvature of policy fitting, which is why LOCAL solves for it in closed form and regresses the logit changes that move the policy.

[![Project page](https://img.shields.io/badge/project-page-2a54a0)](https://agent-lab.github.io/local-curvature-advantage-policy-optimization/)
[![Paper](https://img.shields.io/badge/paper-PDF-a51866)](https://arxiv.org/pdf/2612.04462)
[![arXiv](https://img.shields.io/badge/arXiv-2612.04462-b31b1b)](https://arxiv.org/abs/2612.04462)
[![Deploy website](https://github.com/agent-lab/local-curvature-advantage-policy-optimization/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/agent-lab/local-curvature-advantage-policy-optimization/actions/workflows/deploy-pages.yml)

[**Project page**](https://agent-lab.github.io/local-curvature-advantage-policy-optimization/) | [Paper (PDF)](https://arxiv.org/pdf/2612.04462) | [arXiv](https://arxiv.org/abs/2612.04462) | [Website source](website/)

## Abstract

Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (*Local-Curvature Advantage Logit Regression*), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fisher curvature in logit space and that its local linearization recovers NPG. We further derive a first-order implementation and a Top-*K* approximation that makes the method practical for very large action spaces. LOCAL outperforms strong baselines on Atari and Procgen and performs comparably to PPO and GRPO in LLM post-training with RLHF and RLVR, showing that properly handling this seemingly redundant degree of freedom is important for policy learning with function approximation.
 
## Citation

```bibtex
@inproceedings{huo2027local,
  title   = {{LOCAL}: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization},
  author  = {Huo, Yingxiao and Zhou, Yihe and Nenu, Adrian Mircea and B{\"o}hmer, Wendelin and Sun, Mingfei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2027}
}
```
