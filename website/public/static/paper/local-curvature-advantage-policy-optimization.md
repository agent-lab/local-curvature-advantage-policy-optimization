# LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

Yingxiao Huo, Yihe Zhou\*, Adrian Mircea Nenu\*, Wendelin Böhmer, Mingfei Sun

\* Equal contribution

*A plain-Markdown rendering of the paper, generated from its LaTeX source, with section, equation, theorem, figure and table numbers that match the PDF. The figures are images in the PDF, so here each keeps its caption.*

## Abstract

Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (***Lo**cal-**C**urvature **A**dvantage **L**ogit Regression*), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fisher curvature in logit space and that its local linearization recovers NPG. We further derive a first-order implementation and a Top-$K$ approximation that makes the method practical for very large action spaces. LOCAL outperforms strong baselines on Atari and Procgen and performs comparably to PPO and GRPO in LLM post-training with RLHF and RLVR, showing that properly handling this seemingly redundant degree of freedom is important for policy learning with function approximation.

## 1 Introduction

Reinforcement learning (RL) provides a general framework for sequential decision making, with applications ranging from visual control (Mnih et al. 2015) to post-training large language models through reinforcement learning from human feedback (Bai et al. 2022, RLHF) and reinforcement learning with verifiable rewards (Shao et al. 2024, RLVR). A central challenge, however, is that the magnitude of a parameter update does not directly characterize the resulting change in the policy distribution. This has motivated curvature-aware policy optimization methods, which measure updates according to their effect on the policy rather than solely in parameter space (Schulman et al. 2015, 2017; Wu et al. 2017). Natural Policy Gradient (Kakade 2001, NPG) and Policy Mirror Descent (Geist et al. 2019, PMD) provide two closely related views of such curvature-aware optimization. NPG aggregates the local curvature of the policy distribution over the state-action distribution induced by the current policy, yielding a parameter-space Fisher information matrix. PMD instead performs policy improvement directly in distribution space: at each state, it constructs an improved policy by solving a KL-regularized optimization problem, thereby incorporating the local curvature of the policy distribution into the update (Xiao 2022; Alfano et al. 2023). Although these approaches operate at different levels, they coincide in an important special case. For tabular softmax policies with negative-entropy mirror maps, both NPG and PMD induce the same Boltzmann policy update (Agarwal et al. 2021; Xiao 2022).

This equivalence reveals a subtle ambiguity that is largely irrelevant in the tabular setting but becomes important under function approximation. In logit space, the tabular update can be represented by adding a scaled advantage to the current logits. Following AMPO (Alfano et al. 2023), we use this representation to fit the policy logits directly. However, the corresponding target logits are not unique: adding the same constant to all action logits at a given state leaves the softmax policy unchanged because the common factor cancels during normalization. Hence, for every state, the target logits are defined only up to an arbitrary state-dependent offset (SDO). Existing analyses typically treat this offset as negligible because it has no effect on the resulting tabular policy (Agarwal et al. 2021; Alfano et al. 2023). However, under function approximation, this apparently redundant degree of freedom is no longer innocuous. A neural policy cannot generally match all tabular targets exactly, and the choice of SDO changes the regression problem used to fit the policy. In particular, fixing the SDO, for example implicitly setting it to zero, forces the optimizer to match not only the relative logit differences that determine the policy, but also a common logit offset that has no effect on the policy distribution itself. We show that this introduces an additional curvature component into the fitting objective. As a result, the curvature of the regression problem no longer coincides with the local Fisher curvature underlying the corresponding PMD update.

This observation motivates a simple principle: when fitting a curvature-aware policy target, nuisance directions that do not affect the policy should be removed rather than arbitrarily fixed. Based on this principle, we introduce LOCAL (***Lo**cal-**C**urvature **A**dvantage **L**ogit Regression*), a logit-regression formulation that analytically optimizes the SDO for every state during policy fitting. The optimal offset removes the common component of the logit update by centering it under the old policy, so that the regression loss depends only on policy-relevant relative logit changes. We show that the resulting objective preserves the local Fisher curvature of the categorical policy in logit space. Moreover, when the neural policy is locally linearized around the current parameters, the resulting update recovers NPG. Thus, LOCAL provides a direct bridge between state-wise PMD and parameter-space NPG without explicitly constructing or inverting a parameter-space Fisher matrix. We further derive an average-regret bound and show that the optimal SDO minimizes this bound over offset choices for fixed realized logit updates.

LOCAL is optimized with standard minibatch first-order updates, recomputing the optimal SDO from the current logits at each step. For large action spaces, where exact SDO computation requires storing full old-policy logits or probabilities, we introduce a Top-$K$ approximation using only the most probable actions. Our analysis shows that Top-$K$ affects only the fitting-error term in this bound, with the additional error controlled by the omitted old-policy mass and the normalized logit-displacement range. We evaluate LOCAL on Atari (Bellemare et al. 2013), Procgen (Cobbe et al. 2020), and LLM post-training with RLHF for helpful and harmless dialogue and RLVR for mathematical reasoning. LOCAL outperforms strong baselines on Atari and Procgen and performs comparably to PPO and GRPO in LLM post-training, and ablations in both domains show the practical importance of optimizing the SDO.

Our contributions are as follows.

- We introduce LOCAL, which analytically profiles out the SDO, and show that the resulting logit-regression objective preserves the local Fisher curvature of the policy. We further establish that the optimal SDO minimizes the regret upper bound over offset choices for fixed realized logit updates, and that LOCAL attains the smallest regret guarantee among SDO training rules.

- We develop a practical minibatch implementation, together with a Top-$K$ approximation that substantially reduces the storage cost for large action spaces. We show that Top-$K$ affects only the fitting-error term in the regret bound, with its contribution controlled by the omitted old-policy mass.

- We show that LOCAL outperforms strong baselines on Atari and Procgen and performs comparably to PPO and GRPO in RLHF and RLVR, and that ablations in both domains confirm the importance of optimizing the SDO.

## 2 Preliminaries

We consider a discounted Markov decision process with bounded rewards $M=(\mathcal S,\mathcal A,P,r,\gamma,\rho_0)$. Let $J(\pi)$ denote the unnormalized discounted return from the initial distribution $\rho_0$, $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ the advantage, and $d_{\rho_0}^{\pi}$ the normalized discounted state-visitation distribution. Full definitions are given in Appendix A.1. For discrete actions, we use the softmax policy $\pi(a| s)=\frac{\exp(z^s(a))}{\sum_{b\in\mathcal A}\exp(z^s(b))}$, with logit vector $\boldsymbol{z}^s\in\mathbb R^{|\mathcal A|}$ and probability vector $\boldsymbol{\pi}^s=(\pi(a| s))_{a\in\mathcal A}$. For a differentiable policy $\pi_{\boldsymbol{\theta}}$, policy gradient (PG) (Sutton et al. 1999) follows $\nabla_{\boldsymbol{\theta}} J(\pi_{\boldsymbol{\theta}})$ in the Euclidean geometry of parameter space $\nabla_{\boldsymbol{\theta}} J(\pi_{\boldsymbol{\theta}}) =\frac{1}{1-\gamma}\mathbb E_{s\sim d_{\rho_0}^{\pi_{\boldsymbol{\theta}}},\,a\sim\pi_{\boldsymbol{\theta}}(\cdot|s)} \left[A^{\pi_{\boldsymbol{\theta}}}(s,a)\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a|s)\right].$ NPG instead accounts for how parameter changes affect the policy distribution, using the direction $\boldsymbol{F}_{\boldsymbol{\theta}}^\dagger\nabla_{\boldsymbol{\theta}} J(\pi_{\boldsymbol{\theta}})$ (Kakade 2001), where $\boldsymbol{F}_{\boldsymbol{\theta}} =\mathbb E_{s\sim d_{\rho_0}^{\pi_{\boldsymbol{\theta}}},\,a\sim\pi_{\boldsymbol{\theta}}(\cdot|s)} \left[\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a| s)\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a|s)^\top\right]$ is the parameter-space Fisher and $\dagger$ denotes the Moore-Penrose pseudoinverse. For tabular softmax policies, NPG induces the same update as the state-wise PMD (Xiao 2022; Alfano et al. 2023):

**Definition 1** (State-wise policy mirror descent). For a step size $\eta>0$, define

$$
\boldsymbol{q}^\star(\cdot| s) = \arg\max_{\boldsymbol{q}\in\Delta(\mathcal A)} \bigg\{ \left\langle\boldsymbol{q},A^\pi(s,\cdot)\right\rangle - \frac{1}{\eta} D_{\mathrm{KL}}\left(\boldsymbol{q}\,\Vert\,\boldsymbol{\pi}^s\right) \bigg\}. \tag{1}
$$

For a softmax policy, the following lemma yields the update rule.

**Lemma 1** (State-wise update in softmax logit coordinates (Xiao 2022; Agarwal et al. 2021; Alfano et al. 2023)). For a fixed state $s$, let $\boldsymbol{q}^{\star}(\cdot | s)$ be the solution of Equation (1). For any softmax logit vector $\boldsymbol{z}^{s,\star}$ representing $\boldsymbol{q}^{\star}(\cdot | s)$, there exists $c(s)\in\mathbb R$ such that

$$
\boldsymbol{z}^{s,\star} = \boldsymbol{z}^s+\eta A^\pi(s,\cdot)+c(s)\boldsymbol{1}, \qquad \boldsymbol{q}^\star(\cdot| s) = \frac{\exp\!\left(\boldsymbol{z}^{s,\star}\right)} {\sum_{b\in\mathcal{A}}\exp\!\left(z^{s,\star}(b)\right)}. \tag{2}
$$

We call $c(s)$ a *state-dependent offset* (SDO), where $\boldsymbol{1}\in\mathbb R^{|\mathcal A|}$ is the all-ones vector. Because $c(s)\boldsymbol{1}$ adds the same scalar to every action logit at state $s$, it is canceled by softmax normalization and therefore does not change $\boldsymbol{q}^\star(\cdot| s)$.

## 3 LOCAL: Local-Curvature Advantage Logit Regression

### 3.1 Profiling the State-Dependent Offset

State-wise policy mirror descent fixes a unique target policy but not a unique set of target logits. At update $k$, let $\pi_k$ have logits $\boldsymbol{z}_k$, and write $d_k\coloneqq d_{\rho_0}^{\pi_k}$. By Lemma 1, all logits representing $\boldsymbol{q}_k^\star(\cdot| s)$ form the equivalence class $\mathcal T_k(s) = \left\{ \boldsymbol{z}_k^s+\eta A^{\pi_k}(s,\cdot)+c(s)\boldsymbol{1} : c(s)\in\mathbb R \right\},$ where $c(s)$ is a scalar function and $\boldsymbol{1}$ is the all-ones vector. Every member of $\mathcal T_k(s)$ represents the same target policy. Let $\mathcal Z$ denote a restricted class of functions $\boldsymbol{z}:\mathcal S\to\mathbb R^{|\mathcal A|}$. The joint fitting problem over $\boldsymbol{z}\in\mathcal Z$ is

$$
\min_{\boldsymbol{z}\in\mathcal Z}\min_{c:\mathcal S\to\mathbb R} \frac{1}{2}\mathbb E_{s\sim d_k}\mathbb E_{a\sim\pi_k(\cdot| s)}\left[\big(z^s(a)-z_k^s(a)-\eta A^{\pi_k}(s,a)-c(s)\big)^2\right]. \tag{3}
$$

We seek to find the optimal $c$ as given below.

**Proposition 1** (Optimal state-dependent offset). Fix a state $s$ and a policy $\pi_k(\cdot| s)$. For a fixed candidate logit function $\boldsymbol{z}\in\mathcal Z$, the unique minimizer in Equation (3) is

$$
c_{\boldsymbol{z}}^\star(s) = \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ z^s(a) - z_k^s(a) - \eta A^{\pi_k}(s,a) \right] = \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ z^s(a) - z_k^s(a) \right]. \tag{4}
$$

The proof is provided in Appendix A.2.

Therefore, profiling out the state-dependent offset yields the following objective

$$
\boxed{ \mathcal L_k(\boldsymbol{z}) = \frac{1}{2} \mathbb E_{s\sim d_k} \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ \big( z^s(a) - z_k^s(a) - c_{\boldsymbol{z}}^\star(s) - \eta A^{\pi_k}(s,a) \big)^2 \right] }\,, \quad \boldsymbol{z}\in\mathcal Z. \tag{5}
$$

### 3.2 Role of the Optimal Offset: A Local Geometry View

The choice of the SDO does not affect an exactly represented softmax policy, but it affects the objective used to fit a restricted logit function class. To make this distinction explicit, define the state-wise logit residual as $\boldsymbol{r}_k^s(\boldsymbol{z}) = \left( r_k^s(a;\boldsymbol{z}) \right)_{a\in\mathcal A} = \boldsymbol{z}^s - \boldsymbol{z}_k^s - \eta A^{\pi_k}(s,\cdot).$ We compare the optimal offset $c_{\boldsymbol{z}}(s)=c_{\boldsymbol{z}}^\star(s)$ with the zero offset $c_{\boldsymbol{z}}(s)=0$ and uniform centering $c_{\boldsymbol{z}}(s)=|\mathcal A|^{-1} \sum_{b\in\mathcal A}r_k^s(b;\boldsymbol{z})$ in the least-squares problem in Equation (3):

$$
\min_{\boldsymbol{z}\in\mathcal Z}\; \frac{1}{2} \mathbb E_{s\sim d_k} \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ \left( r_k^s(a;\boldsymbol{z})-c_{\boldsymbol{z}}(s) \right)^2 \right], \quad c_{\boldsymbol{z}}(s)\in \big\{ c_{\boldsymbol{z}}^\star(s),\, 0,\, \frac{1}{|\mathcal A|} \sum_{b\in\mathcal A} r_k^s(b;\boldsymbol{z}) \big\}. \tag{6}
$$

**Proposition 2** (Offset-induced residual geometries). For every state $s$, let $\boldsymbol{F}_s \coloneqq \mathbb E_{a\sim\pi_k(\cdot| s)}\left[\nabla_{\boldsymbol{z}_k^s}\log\pi_k(a| s)\nabla_{\boldsymbol{z}_k^s}\log\pi_k(a| s)^\top\right]=\operatorname{diag}(\boldsymbol{\pi}_k^s)-\boldsymbol{\pi}_k^s{\boldsymbol{\pi}_k^s}^\top$ denote the state-wise Fisher matrix in logit coordinates. For every logit residual $\boldsymbol{r}_k^s(\boldsymbol{z})$, the per-state least-squares terms in Equation (6) under the optimal SDO, zero offset, and uniform centering are:

$$
\begin{aligned} \textnormal{optimal:}\quad & \frac{1}{2} \boldsymbol{r}_k^s(\boldsymbol{z})^\top \boldsymbol{F}_s \boldsymbol{r}_k^s(\boldsymbol{z}), \qquad \textnormal{zero:}\quad \frac{1}{2} \boldsymbol{r}_k^s(\boldsymbol{z})^\top \left[ \boldsymbol{F}_s + \boldsymbol{\pi}_k^s{\boldsymbol{\pi}_k^s}^\top \right] \boldsymbol{r}_k^s(\boldsymbol{z}), \\ \textnormal{uniform:}\quad & \frac{1}{2} \boldsymbol{r}_k^s(\boldsymbol{z})^\top \bigg[ \boldsymbol{F}_s + \big( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \big) \big( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \big)^\top \bigg] \boldsymbol{r}_k^s(\boldsymbol{z}). \end{aligned} \tag{7}
$$

The proof is provided in Appendix A.3.

The identities in Proposition 2 hold state-wise and therefore remain valid when the state-wise losses are averaged under any state distribution or over a finite collection of sampled states. They provide a geometric interpretation of the fitting objective: with the optimal SDO, the approximation error of the logit displacement is measured by the state-wise Fisher seminorm $\frac{1}{2}\|\boldsymbol{r}_k^s(\boldsymbol{z})\|_{\boldsymbol{F}_s}^2$. In contrast, zero offset and uniform centering introduce additional positive-semidefinite terms into the local curvature and generally do not preserve this Fisher geometry exactly. Optimizing the SDO therefore ensures that the approximation error is evaluated under the state-wise Fisher geometry. This motivates the name ***Lo**cal-**C**urvature **A**dvantage **L**ogit Regression* (LOCAL).

**Example 1** (Offset rules under a restricted logit class). Consider one state with $\boldsymbol{\pi}_k^s=(0.8,0.15,0.05)$, $A^{\pi_k}(s,\cdot)=(0.35,-1.65,-0.65)$, and $\eta=1$, and restrict the feasible logit displacements to $\mathcal Z\coloneqq\{\boldsymbol{z}:\boldsymbol{z}^s-\boldsymbol{z}_k^s=(\alpha,0,0),\ \alpha\in\mathbb R\}$. Since $\mathcal Z$ is not closed under arbitrary SDOs, the three objectives in Proposition 2 select different candidate logits. Their resulting Fisher residuals are $\frac{3}{80}\;(\textnormal{optimal}) < \frac{5119}{115600}\;(\textnormal{uniform}) \ll \frac{3511}{10000}\;(\textnormal{zero})$. Negative-entropy AMPO (Alfano et al. 2023) fits the fixed representative $Q^{\pi_k}(s,\cdot)=A^{\pi_k}(s,\cdot)+V^{\pi_k}(s)$ and produces the residual $\frac{3}{80}+\frac{4}{25}(V^{\pi_k}(s)-\frac{7}{5})^2$. Profiling the SDO instead gives the Fisher projection and removes fitting error caused only by the selected equivalent logit representative.

### 3.3 Neural Reparameterization

The logit-space construction extends to any differentiable neural parameterization. Let $\Theta\subseteq\mathbb R^p$ and let $g:\Theta\to(\mathbb R^{|\mathcal A|})^{\mathcal S}$ map shared parameters to logits, $g(\boldsymbol{\theta})=\boldsymbol{z}_{\boldsymbol{\theta}}$; write $\boldsymbol{z}_k=\boldsymbol{z}_{\boldsymbol{\theta}_k}$, $\pi_k=\pi_{\boldsymbol{\theta}_k}$, $\boldsymbol{\pi}_k^s=\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s$, and $d_k\coloneqq d_{\rho_0}^{\pi_{\boldsymbol{\theta}_k}}$. At the population level, we restrict the feasible class in Equation (5) to $g(\Theta)$ and minimize $\mathcal L_k(g(\boldsymbol{\theta}))$ over $\boldsymbol{\theta}\in\Theta$.

**Local connection with NPG.** We now show the above optimal SDO is inherently connected to NPG. Let $\boldsymbol{J}_k^s\coloneqq\left.\partial\boldsymbol{z}_{\boldsymbol{\theta}}^s/\partial\boldsymbol{\theta}^\top\right|_{\boldsymbol{\theta}=\boldsymbol{\theta}_k}$ and linearize the logit displacement as $\boldsymbol{z}_{\boldsymbol{\theta}_k+\Delta\boldsymbol{\theta}}^s-\boldsymbol{z}_{\boldsymbol{\theta}_k}^s\approx\boldsymbol{J}_k^s\Delta\boldsymbol{\theta}$. By Proposition 2, the quadratic term of the linearized optimal SDO objective is

$$
\frac{1}{2}\mathbb E_{s\sim d_k} \left[(\boldsymbol{J}_k^s\Delta\boldsymbol{\theta})^\top\boldsymbol{F}_s(\boldsymbol{J}_k^s\Delta\boldsymbol{\theta})\right] = \frac{1}{2}\Delta\boldsymbol{\theta}^\top \mathbb E_{s\sim d_k} \left[{\boldsymbol{J}_k^s}^\top\boldsymbol{F}_s\boldsymbol{J}_k^s\right] \Delta\boldsymbol{\theta} . \tag{8}
$$

The matrix above is the parameter-space Fisher obtained by pulling back the state-wise Fisher through the logit map. Together with the policy gradient linear term $\boldsymbol{g}_k\coloneqq\mathbb E_{s\sim d_k}[{\boldsymbol{J}_k^s}^\top\boldsymbol{F}_sA^{\pi_k}(s,\cdot)]$, its minimum-norm solution is the NPG direction $\Delta\boldsymbol{\theta}_{\mathrm{NPG}}=\eta\boldsymbol{F}_{\boldsymbol{\theta},k}^{\dagger}\boldsymbol{g}_k$, where $\boldsymbol{F}_{\boldsymbol{\theta},k}\coloneqq\mathbb E_{s\sim d_k}[{\boldsymbol{J}_k^s}^\top\boldsymbol{F}_s\boldsymbol{J}_k^s]$. Thus, the locally linearized optimal SDO objective recovers NPG, while LOCAL directly fits the finite logit displacement. Zero offset and uniform centering generally alter this local geometry through their additional terms.

**Example 2** (Fitting accuracy under nonlinear shared logits). Consider the two-state MDP of Kakade (2001). Staying at $s_i$ or $s_j$ yields reward $1$ or $2$, while switching yields $0$ and changes the state. The preferred behavior therefore switches at $s_i$ and stays at $s_j$. Using the shared logit map $g(\boldsymbol{\theta})=\boldsymbol{z}_{\boldsymbol{\theta}}$, we set $\boldsymbol{z}_{\boldsymbol{\theta}}^{s_i}=(0,\theta_1)^\top$ and $\boldsymbol{z}_{\boldsymbol{\theta}}^{s_j}=(0,\theta_2+\theta_1^2)^\top$. With the first action logit fixed to zero, the second equals the log-odds of the second action relative to the first. We compare PG, NPG, exact LOCAL, and approximate LOCAL with $50$ or $200$ fitting steps. At each policy update, exact LOCAL analytically inverts this nonlinear map to match the state-wise target exactly. Approximate LOCAL instead starts from the current parameters and applies gradient descent steps to fit the objective. **Result.** As shown in the figure, PG remains in a lower-return region, whereas NPG and exact LOCAL approach the preferred policy. Increasing the fitting budget from $50$ to $200$ steps moves approximate LOCAL closer to the exact update in both return and policy trajectory. Appendix B.1 provides complete details.

### 3.4 Theoretical analysis: Regret Bound for Realized Logit Updates

We now show that the optimal SDO gives the smallest member of the corresponding family of $L_2$-controlled regret upper bounds in terms of the realized population fitting error for a fixed realized policy sequence, and then compare policies trained with different SDO rules. Let $\pi^\star$ be a fixed comparator policy and write $d^\star=d_{\rho_0}^{\pi^\star}$. For each iteration $k$, define the old-policy fitting distribution $\mu_k(s,a)=d_k(s)\pi_k(a| s).$

**Assumption 1** (State-action concentrability). There exists $C_\mu < \infty$ such that for all $k \geq 0$,

$$
\mathbb{E}_{(s,a)\sim \mu_k}\Big[\Big(\frac{d^\star(s)\pi_{k+1}(a| s)}{\mu_k(s,a)}\Big)^2\Big]\leq C_\mu\quad \text{and}\quad \mathbb{E}_{(s,a)\sim \mu_k}\Big[\Big(\frac{d^\star(s)\pi^\star(a| s)}{\mu_k(s,a)}\Big)^2\Big]\leq C_\mu \tag{9}
$$

The concentrability coefficient $C_\mu$ quantifies how well the old-policy fitting distribution $\mu_k$ covers the distributions $d^\star(s)\pi_{\boldsymbol{\theta}_{k+1}}(a\mid s)$ and $d^\star(s)\pi^\star(a\mid s)$. Similar $L_2$ concentrability assumptions appear in approximate PMD and NPG analyses (Alfano et al. 2023; Cayci et al. 2024; Yuan et al. 2023). As in these works, the coefficient can be large when the fitting distribution assigns little probability to state-action pairs that are important under the target distributions. Although softmax policies assign positive action probabilities, these probabilities may approach zero during training, so this assumption is not automatically satisfied in practice.

For arbitrary SDOs $c_k:\mathcal S\rightarrow\mathbb R$, define

$$
\varepsilon_{k,c_k}^s(a)\coloneqq\eta^{-1}\!\left[z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)-c_k(s)\right]-A^{\pi_k}(s,a),\quad \varepsilon_k^s(a)\coloneqq\varepsilon_{k,c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star}^s(a). \tag{10}
$$

Summarize the realized population fitting error over $T$ updates by

$$
\varepsilon_{c,T}^2\coloneqq\frac{1}{T}\sum_{k=0}^{T-1}\mathbb E_{\mu_k}\!\left[\left(\varepsilon_{k,c_k}^s(a)\right)^2\right],\qquad \varepsilon_T^2\coloneqq\left.\varepsilon_{c,T}^2\right|_{c_k(s)=c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)}=\frac{2}{\eta^2T}\sum_{k=0}^{T-1}\mathcal L_k(\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}). \tag{11}
$$

**Theorem 1** (Optimal SDO minimizes the fitting error term). Under Assumption 1, let the comparator $\pi^\star$ be an optimal policy, i.e., $\pi^\star\in\arg\max_{\pi}J(\pi)$. Let $D_0\coloneqq\mathbb E_{s\sim d^\star}\left[D_{\mathrm{KL}}\left(\boldsymbol{\pi}^{s,\star}\Vert\boldsymbol{\pi}_0^s\right)\right] \in (0, \infty).$ Recall the bounded reward $|r(s,a)|\leq R_{\max}, \forall s\in \mathcal S, a\in \mathcal A,$ the advantages satisfy $|A^{\pi_k}(s,a)|\leq B_A= \frac{2R_{\max}}{1-\gamma},\forall k,s,a$. With the fixed step size $\eta=\sqrt{2D_0/(B_A^2T)}$, for every collection of SDOs $\{c_k:\mathcal S\rightarrow\mathbb R\}_{k=0}^{T-1}$ evaluated on the same realized logit displacements,

$$
\frac{1}{T}\sum_{k=0}^{T-1}\left(J(\pi^\star)-J(\pi_k)\right) \leq{\mathcal C_1}T^{-\frac{1}{2}}+\mathcal C_2 \varepsilon_T=\min_{\{c_k:\mathcal S\rightarrow\mathbb R\}_{k=0}^{T-1}}\left\{ {\mathcal C_1}T^{-\frac{1}{2}}+\mathcal C_2 \varepsilon_{c,T} \right\}. \tag{12}
$$

where $\mathcal C_1\coloneqq B_A\sqrt{2D_0}/(1-\gamma)$ and $\mathcal C_2\coloneqq 2\sqrt{C_\mu}/(1-\gamma)$. Moreover, $\varepsilon_{c,T}^2=\varepsilon_T^2+\frac{1}{\eta^2T}\sum_{k=0}^{T-1}\mathbb E_{s\sim d_k}\Big[\big(c_k(s)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)\big)^2\Big].$

The proof is in Appendix A.4. The first term in Equation (12) is the usual $O(T^{-1/2})$ optimization term, while the second term depends on the realized population fitting error. For the same realized logit displacements, the decomposition in Theorem 1 shows that any SDO other than $c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)$ adds a nonnegative squared error. The optimal SDO removes this action-independent component and consequently gives the smallest $L_2$-based regret upper bound for the realized policy sequence.

To compare training rules, let $c_{\boldsymbol{z}}(s)$ be any SDO rule in Equation (6), i.e., an action-independent offset that may depend on $\boldsymbol{z}$ and $\pi_k$, and let $\mathcal L_k^{c}(\boldsymbol{z})$ denote the corresponding objective, so that $\mathcal L_k^{c^\star}=\mathcal L_k$. Starting from $\boldsymbol{z}_0$, training with rule $c$ selects $\boldsymbol{z}_{k+1}^{c}\in\arg\min_{\boldsymbol{z}\in\mathcal Z}\mathcal L_k^{c}(\boldsymbol{z})$ and produces the policies $\pi_k^c$. Define the uniform fitting errors $\bar\varepsilon(c)^2\coloneqq\sup_{\boldsymbol{z}_k\in\mathcal Z}\frac{2}{\eta^2}\mathcal L_k(\boldsymbol{z}_{k+1}^{c})$ and $\bar\varepsilon_{c}(c)^2\coloneqq\sup_{\boldsymbol{z}_k\in\mathcal Z}\frac{2}{\eta^2}\mathcal L_k^{c}(\boldsymbol{z}_{k+1}^{c})$, which measure the updates selected by rule $c$ under the Fisher geometry of LOCAL and under the rule’s own offset, respectively.

**Corollary 1** (Comparison of SDO training rules). Under the conditions of Theorem 1, suppose that Assumption 1 holds along the policy sequences of both $c^\star$ and $c$. Then, for every SDO rule $c$,

$$
\frac{1}{T}\sum_{k=0}^{T-1}\left(J(\pi^\star)-J(\pi_k^c)\right) \leq{\mathcal C_1}T^{-\frac{1}{2}}+\mathcal C_2\,\bar\varepsilon(c), \qquad \bar\varepsilon(c^\star)\leq\bar\varepsilon(c)\leq\bar\varepsilon_{c}(c) \tag{13}
$$

where $\mathcal C_1\coloneqq B_A\sqrt{2D_0}/(1-\gamma)$ and $\mathcal C_2\coloneqq 2\sqrt{C_\mu}/(1-\gamma)$.

The proof is in Appendix A.5. Therefore, among SDO training rules, including zero offset, uniform centering, and the $Q$-based representative of negative-entropy AMPO ($c_{\boldsymbol{z}}(s)=\eta V^{\pi_k}(s)$), LOCAL gives the smallest regret upper bound.

### 3.5 Practical Algorithm and Top-$K$ Approximation for Large Action Spaces

**Practical Objective.** At iteration $k$, we roll out the current policy $\pi_k$ to collect a batch of state–action pairs $\mathcal D_k=\{(s_t,a_t)\}_{t=1}^{N}$ and estimate their advantages $\{\widehat A_t\}_{t=1}^{N}$. For a sampled state–action pair $(s_t,a_t)$ and a candidate logit function $\boldsymbol{z}_{\boldsymbol{\theta}}\in\mathcal Z$, define the optimal SDO $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s_t) \coloneqq \sum_{b\in\mathcal A} \pi_k(b| s_t) \left[ z_{\boldsymbol{\theta}}^{s_t}(b) - z_{\boldsymbol{\theta}_k}^{s_t}(b) \right].$ Given a minibatch $\mathcal B\subseteq\mathcal D_k$, the empirical actor loss is

$$
\widehat{\mathcal L}_k(\boldsymbol{\theta}) = \frac{1}{2|\mathcal B|} \sum_{t\in\mathcal B} \left( z_{\boldsymbol{\theta}}^{s_t}(a_t) - z_{\boldsymbol{\theta}_k}^{s_t}(a_t) - c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s_t) - \eta\widehat A_t \right)^2, \qquad \boldsymbol{\theta}\in\Theta. \tag{14}
$$

The old-policy logits, probabilities, and advantage estimates are held fixed throughout the update. We optimize Equation (14) for a fixed number of minibatches and use the resulting logit as $\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}$.

**Top-$K$ approximation for large action spaces.** When the action space contains tens of thousands of tokens, storing the full old-policy logit vector or probability distribution at every generated token can therefore introduce substantial memory overhead. In LLM post-training, the next-token distribution of an LLM is often concentrated on a relatively small subset of the vocabulary. We use this property to approximate the optimal SDO using only the $K$ tokens with the largest probabilities under the old policy. For each sampled state $s_t$, let $\mathcal T_t^K=\operatorname{TopK}(\boldsymbol{\pi}_k^{s_t},K), 1 \leq K \leq |\mathcal A|,$ denote the old-policy Top-$K$ support. We normalize the retained probabilities as $\overline{\pi}_k^K(b| s_t) = \pi_k(b| s_t)/ \sum_{j\in\mathcal T_t^K}\pi_k(j| s_t)$ for $b\in\mathcal T_t^K$. Define the approximated optimal SDO $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^{K}(s_t) \coloneqq\sum_{b\in\mathcal T_t^K} \overline{\pi}_k^K(b| s_t) \left[ z_{\boldsymbol{\theta}}^{s_t}(b) - z_{\boldsymbol{\theta}_k}^{s_t}(b) \right].$ By replacing $c^\star_{\boldsymbol{z}_{\boldsymbol{\theta}}(s_t)}$ in Equation (14) with $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^{K}(s_t)$, we obtain the practical Top-$K$ LOCAL objective. Corollary 2 in Appendix A.6 shows that, for fixed realized logit displacements, Top-$K$ adds exactly its normalized mean-squared SDO error to squared fitting residual. The error is bounded by the average squared product of omitted policy mass and the range of normalized logit displacements, and changes only the residual-dependent regret term.

## 4 Experimental results

We evaluate LOCAL in two representative regimes with softmax policies: discrete controls with convolutional networks, and large language model post-training with Transformer architectures.

### 4.1 Discrete Controls

**Experiment Setup.** We first evaluate LOCAL on Atari (Bellemare et al. 2013) and Procgen (Cobbe et al. 2020), comparing LOCAL with PPO (Schulman et al. 2017), ACKTR (Wu et al. 2017), V-MPO (Song et al. 2020) and MDPO (Tomar et al. 2022). Details are in Appendix B.2.

**Table 1.** Aggregate normalized performance on Atari and Procgen over 5 random seeds. IQM and median superscripts are bootstrap standard errors obtained by resampling observed seeds within each fixed environment ($200{,}000$ replicates).

| Algorithm | Atari HNS IQM ($\pm$ bootstrap SE) | Atari HNS Mean ($\pm$ seed SD) | Atari HNS Median ($\pm$ bootstrap SE) | Procgen normalized score IQM ($\pm$ bootstrap SE) | Procgen normalized score Mean ($\pm$ seed SD) | Procgen normalized score Median ($\pm$ bootstrap SE) |
|:---|:---|:---|:---|:---|:---|:---|
| LOCAL | **151.39**$^{\pm 5.53}$ | **812.96**$^{\pm 177.62}$ | **141.53**$^{\pm 4.83}$ | **42.48**$^{\pm 2.69}$ | **43.56**$^{\pm 4.75}$ | **39.12**$^{\pm 3.68}$ |
| V-MPO | $45.86^{\pm 2.08}$ | $226.79^{\pm 7.43}$ | $34.50^{\pm 3.55}$ | $5.87^{\pm 1.76}$ | $3.57^{\pm 8.13}$ | $7.61^{\pm 2.93}$ |
| ACKTR | $74.24^{\pm 3.64}$ | $296.79^{\pm 18.12}$ | $77.14^{\pm 7.24}$ | $5.15^{\pm 1.42}$ | $11.09^{\pm 10.51}$ | $3.83^{\pm 1.29}$ |
| PPO | $104.19^{\pm 3.15}$ | $322.49^{\pm 30.01}$ | $93.03^{\pm 9.40}$ | $26.00^{\pm 3.40}$ | $34.25^{\pm 7.03}$ | $18.80^{\pm 4.23}$ |
| MDPO | $105.12^{\pm 4.84}$ | $426.62^{\pm 52.38}$ | $86.49^{\pm 7.97}$ | $6.23^{\pm 1.02}$ | $11.21^{\pm 2.89}$ | $5.37^{\pm 1.70}$ |

**Atari Games.** As shown in Table 1, LOCAL achieves the highest IQM, mean, and median Atari HNS, outperforming the strongest baseline for each metric by $44.0\%$, $90.6\%$, and $52.1\%$, respectively. Specifically, MDPO is the strongest baseline in terms of IQM and mean, while PPO has the strongest baseline median. Accordingly, the seed standard deviation of the mean for LOCAL is noticeably larger than those of the baselines. This variability is highly concentrated in `VideoPinball` and `Gopher`: excluding these two environments reduces the standard deviation to $18.74$ (Atari Results without `VideoPinball` and `Gopher` are provided in Table 16). Figures 4 and 5 and Table 15 provide the learning curves and per-environment HNS results. Our baselines are also competitive with prior implementations. Related Atari results are reported in Le et al. (2022); Huang et al. (2022); Wu et al. (2017); Schulman et al. (2017).

**Procgen.** As shown in Table 1, LOCAL outperforms the strongest baseline PPO on all three aggregate metrics, including an IQM increase from $26.00$ to $42.48$, with lower variability (Table 1). Per-environment learning curves are in Figure 6.

### 4.2 Large Language Model Post-Training

> **Figure 1.** RLHF training results across four Llama and Qwen models. We report all RLHF training diagnostics in Figure 11.

**Experiment Setup.** We next evaluate LOCAL with autoregressive language models, where the softmax action space corresponds to the model vocabulary. We conduct RLHF and RLVR experiments with Qwen (Yang, Yang, et al. 2024) and Llama models (Team 2024) ranging from 3B to 8B parameters. For RLHF, we compare standard PPO with LOCAL using the same GAE advantages. For RLVR, we perform two paired comparisons: PPO with LOCAL using the same GAE advantages, and GRPO with LOCAL using group-relative advantages. Across all comparisons, we keep the model initialization, rollout settings, reward signal, advantage estimator, optimizer, and training budget fixed, and change only the actor objective. The detailed configuration is in Appendix B.3.

**RLHF and RLVR.** Figure 1 summarizes the RLHF results across four Llama and Qwen models. LOCAL consistently achieves higher training reward than PPO while maintaining a similar scale of KL divergence. Over four different models, LOCAL improves the final reward from $18.6$ to $19.2$, $14.0$ to $16.6$, $14.4$ to $17.0$, and $14.9$ to $16.5$. With three training seeds, the Math Avg. difference between LOCAL and the corresponding baseline ranges from $0.00$ to $+2.09$ points across the eight comparisons in Table 2. General Avg. differs from the baseline by $-0.11$ to $+1.16$ points. LOCAL therefore performs comparably to PPO and GRPO in mathematical reasoning and does not degrade the models’ general capabilities. In three of the four comparisons on 3B models, it also retains the required answer format on HotpotQA better than the baselines (Table 12). The appendix further reports an RLHF evaluation with reward models not used in training (Appendix C.8.1), the regression loss of LOCAL (Appendix C.9.3), and the sensitivity to $\eta$ on Atari and Procgen (Appendix C.4).

**KL loss and Entropy.** KL loss and token entropy are important stability diagnostics in LLM post-training. In Figures 1 and 11 to 13, we report the KL loss as the token average of the sampled-action estimate of $D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}(\cdot|s)\Vert\pi_{\mathrm{ref}}(\cdot|s))$, over response-token states $s$, where $\pi_{\mathrm{ref}}$ is a frozen copy of the actor at the start of training, and report entropy as the corresponding token average of the full-vocabulary conditional entropy $\mathcal H(\pi_{\boldsymbol{\theta}}(\cdot|s))\coloneqq-\sum_{a\in\mathcal A}\pi_{\boldsymbol{\theta}}(a|s)\log\pi_{\boldsymbol{\theta}}(a|s)$. In most displayed comparisons, LOCAL ends training with a lower KL loss and a higher entropy than PPO or GRPO. In RLHF, entropy under PPO declines for all four models, whereas under LOCAL it rises after a brief initial transient and then plateaus for the two Llama models. We report these as observations only. Neither quantity has a preferred value, we report them to characterize how the training dynamics of the two objectives differ.

**Table 2.** RLVR Average@8 evaluation results. Adv. groups results by advantage estimator, while Method compares LOCAL with the corresponding baseline using the same advantages. Each entry is the mean over three training seeds, with the standard deviation as a subscript, and Base is evaluated once. General Avg. is the mean over GPQA, MMLU-Pro, and HotpotQA, where the HotpotQA score is the mean of EM and F1. Tables 11 and 20 report the per-task scores.

| Model | Adv. | Method | Mathematical Reasoning MATH 500 | Mathematical Reasoning MATH Hard | Mathematical Reasoning GSM 8K | Mathematical Reasoning GSM P1 | Mathematical Reasoning GSM P2 | Mathematical Reasoning AMC 23 | Mathematical Reasoning Avg. | General Capabilities Avg. |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Llama-3.2-3B | Base | Base | 47.35 | 26.02 | 76.18 | 54.85 | 34.14 | 46.56 | 47.52 | 30.26 |
| Llama-3.2-3B | PPO | PPO | 55.63$_{\pm 1.48}$ | 31.68$_{\pm 2.57}$ | **80.96**$_{\pm 0.72}$ | **61.66**$_{\pm 2.39}$ | **42.89**$_{\pm 3.74}$ | 53.02$_{\pm 7.02}$ | 54.31$_{\pm 2.36}$ | 34.27$_{\pm 0.94}$ |
| Llama-3.2-3B | PPO | LOCAL | **56.50**$_{\pm 1.33}$ | **33.25**$_{\pm 1.57}$ | 80.58$_{\pm 0.94}$ | 59.54$_{\pm 2.33}$ | 40.83$_{\pm 2.20}$ | **56.35**$_{\pm 4.45}$ | **54.51**$_{\pm 1.91}$ | **34.58**$_{\pm 0.42}$ |
| Llama-3.2-3B | GRPO | GRPO | 58.77$_{\pm 4.41}$ | 34.22$_{\pm 4.08}$ | 82.14$_{\pm 1.20}$ | 63.07$_{\pm 1.87}$ | 43.91$_{\pm 1.82}$ | 54.58$_{\pm 11.39}$ | 56.11$_{\pm 3.89}$ | 34.20$_{\pm 0.84}$ |
| Llama-3.2-3B | GRPO | LOCAL | **60.68**$_{\pm 1.61}$ | **37.01**$_{\pm 0.87}$ | **82.22**$_{\pm 0.21}$ | **64.88**$_{\pm 1.36}$ | **47.43**$_{\pm 0.85}$ | **56.98**$_{\pm 3.21}$ | **58.20**$_{\pm 1.11}$ | **34.45**$_{\pm 0.52}$ |
| Llama-3.1-8B | Base | Base | 56.27 | 34.43 | 87.59 | 73.93 | 55.68 | 61.56 | 61.58 | 39.46 |
| Llama-3.1-8B | PPO | PPO | 59.01$_{\pm 0.20}$ | 36.02$_{\pm 0.20}$ | 87.82$_{\pm 0.07}$ | **75.20**$_{\pm 0.21}$ | 56.82$_{\pm 0.23}$ | 61.88$_{\pm 1.90}$ | 62.79$_{\pm 0.23}$ | **41.00**$_{\pm 0.16}$ |
| Llama-3.1-8B | PPO | LOCAL | **59.11**$_{\pm 0.64}$ | **36.03**$_{\pm 0.14}$ | **87.99**$_{\pm 0.03}$ | 75.09$_{\pm 0.06}$ | **56.84**$_{\pm 0.32}$ | **63.23**$_{\pm 0.36}$ | **63.05**$_{\pm 0.15}$ | 40.99$_{\pm 0.22}$ |
| Llama-3.1-8B | GRPO | GRPO | **60.38**$_{\pm 0.29}$ | 36.99$_{\pm 0.19}$ | 88.17$_{\pm 0.23}$ | 75.89$_{\pm 0.15}$ | 57.87$_{\pm 0.17}$ | 60.63$_{\pm 0.31}$ | 63.32$_{\pm 0.08}$ | 41.70$_{\pm 0.21}$ |
| Llama-3.1-8B | GRPO | LOCAL | 60.32$_{\pm 0.30}$ | **37.60**$_{\pm 0.09}$ | **88.34**$_{\pm 0.15}$ | **76.15**$_{\pm 0.17}$ | **58.34**$_{\pm 0.48}$ | **63.33**$_{\pm 0.72}$ | **64.01**$_{\pm 0.18}$ | **41.78**$_{\pm 0.26}$ |
| Qwen2.5-3B | Base | Base | 67.97 | 45.19 | 86.14 | 73.10 | 52.18 | 58.44 | 63.84 | 37.89 |
| Qwen2.5-3B | PPO | PPO | 68.66$_{\pm 0.61}$ | **45.94**$_{\pm 0.34}$ | **86.97**$_{\pm 0.08}$ | **74.09**$_{\pm 0.15}$ | **53.18**$_{\pm 0.15}$ | 57.92$_{\pm 0.48}$ | 64.46$_{\pm 0.10}$ | 38.36$_{\pm 0.08}$ |
| Qwen2.5-3B | PPO | LOCAL | **68.89**$_{\pm 0.54}$ | 45.84$_{\pm 0.13}$ | 86.78$_{\pm 0.08}$ | 73.54$_{\pm 0.15}$ | 52.73$_{\pm 0.12}$ | **59.79**$_{\pm 2.13}$ | **64.59**$_{\pm 0.44}$ | **38.51**$_{\pm 0.28}$ |
| Qwen2.5-3B | GRPO | GRPO | 70.50$_{\pm 0.75}$ | 48.28$_{\pm 0.27}$ | **88.46**$_{\pm 0.16}$ | **76.27**$_{\pm 1.58}$ | **57.16**$_{\pm 2.93}$ | **59.58**$_{\pm 0.48}$ | 66.71$_{\pm 0.78}$ | 38.95$_{\pm 0.28}$ |
| Qwen2.5-3B | GRPO | LOCAL | **71.57**$_{\pm 1.01}$ | **49.06**$_{\pm 1.03}$ | 88.25$_{\pm 0.48}$ | 76.01$_{\pm 1.20}$ | 56.35$_{\pm 1.81}$ | **59.58**$_{\pm 2.51}$ | **66.80**$_{\pm 0.72}$ | **40.11**$_{\pm 0.69}$ |
| Qwen2.5-7B | Base | Base | 75.75 | 56.30 | 92.94 | 84.03 | 71.81 | 70.94 | 75.30 | 43.79 |
| Qwen2.5-7B | PPO | PPO | 76.53$_{\pm 0.09}$ | **57.01**$_{\pm 0.20}$ | **93.27**$_{\pm 0.12}$ | 84.13$_{\pm 0.09}$ | 72.16$_{\pm 0.09}$ | 72.60$_{\pm 2.08}$ | **75.95**$_{\pm 0.32}$ | 43.90$_{\pm 0.41}$ |
| Qwen2.5-7B | PPO | LOCAL | **76.65**$_{\pm 0.41}$ | 56.73$_{\pm 0.29}$ | 93.23$_{\pm 0.16}$ | **84.21**$_{\pm 0.03}$ | **72.19**$_{\pm 0.37}$ | **72.71**$_{\pm 1.98}$ | **75.95**$_{\pm 0.17}$ | **44.10**$_{\pm 0.34}$ |
| Qwen2.5-7B | GRPO | GRPO | 76.86$_{\pm 0.43}$ | 57.20$_{\pm 0.38}$ | 93.39$_{\pm 0.08}$ | **84.33**$_{\pm 0.13}$ | 72.26$_{\pm 0.34}$ | 71.67$_{\pm 0.79}$ | 75.95$_{\pm 0.16}$ | **43.90**$_{\pm 0.03}$ |
| Qwen2.5-7B | GRPO | LOCAL | **76.88**$_{\pm 0.13}$ | **57.24**$_{\pm 0.23}$ | **93.40**$_{\pm 0.10}$ | **84.33**$_{\pm 0.16}$ | **72.53**$_{\pm 0.32}$ | **73.13**$_{\pm 0.63}$ | **76.25**$_{\pm 0.12}$ | 43.79$_{\pm 0.32}$ |

### 4.3 Ablations and sensitivity analysis

> **Figure 2.** SDO ablation for RLVR with Qwen2.5-3B-Instruct. The model is evaluated on the same fixed $10\%$ subset of MATH-500 .

**State-dependent Offset.** As shown in Figure 2, at the conservative step size $\eta=0.1$, all three variants remain near the base-model accuracy. At the more aggressive step sizes $\eta\in\{1,10\}$, only the optimal SDO runs avoid accuracy collapse. During later training, both alternatives also have markedly larger KL losses than the optimal SDO, but fail in different ways. Uniform centering shows sustained upward trends in both entropy and response length. Zero offset instead has sharply fluctuating entropy, while response length generally trends downward; for $\eta=10$, it first falls close to zero and then rebounds rapidly. Further Atari results in Appendix C.3 show the same trend for both advantage and $Q$-value based targets. In particular, the Q-value target zero offset variant exactly recovers negative-entropy AMPO (Alfano et al. 2023). RLHF results are also reported in Appendix C.5. Across these tasks, zero offset and uniform centering do not reliably support stable and effective learning, highlighting the practical importance of optimizing the SDO.

> **Figure 3.** Top-$K$ ($K\in\{16,32,64,128,256\}$) for RLVR training of Llama-3.2-3B-Instruct. The model is evaluated on the fixed $10\%$ subset of MATH-500.

**Top-$K$ Approximation.** As shown in Figure 3, even $K=16$ retains approximately $99.6\%$ of the old-policy probability mass, while increasing $K$ beyond $64$ gives only a small absolute increase in coverage. All choices reach a validation mean@16 of approximately $0.43$–$0.45$, with $K=64$ obtaining the highest final validation accuracy. All final evaluation accuracies are approximately $0.57$–$0.59$, and increasing $K$ does not produce a consistent accuracy improvement. The additional peak memory increases from $0.01$ GB for $K=16$ to $0.47$ GB for $K=256$. This remains much smaller than storing full old-policy logit vectors. More results are deferred to Table 17.

## 5 Related Work

**Policy Mirror Descent.** PMD formulates policy improvement as a Bregman-proximal step (Geist et al. 2019; Lan 2023). For tabular MDPs, Xiao (2022) establishes linear convergence with geometrically increasing step sizes. For regularized problems, Zhan et al. (2023) develop generalized PMD with linear convergence guarantees for convex regularizers. Under function approximation, Sherman et al. (2025) replace restrictive closure conditions with variational gradient dominance and establish convergence rates within the policy class. Practical methods differ in how they realize the policy space update with parameterized policies. MPO and V-MPO use EM-style procedures that construct an improved nonparametric target and fit it through weighted maximum likelihood (Abdolmaleki et al. 2018; Song et al. 2020). MDPO instead approximately solves the proximal objective through multiple gradient steps (Tomar et al. 2022). AMPO fits the dual mirror-descent target by regression, accommodating general score parameterizations and mirror maps (Alfano et al. 2023). PMD-mean regresses log-policy ratios against centered rewards and characterizes the additional $\chi^2$ regularization induced by its approximation of the log-partition term (Xu et al. 2026). *Comparison with PMD methods.* Negative-entropy AMPO regresses toward the fixed $Q$-based representative $\boldsymbol{z}^s+\eta Q^{\pi}(s,\cdot)$ without optimizing the SDO (Alfano et al. 2023), which induces the same exact policy as the advantage-based target in LOCAL. LOCAL instead optimizes the SDO and measures the remaining fitting error in the state-wise Fisher geometry without this extra penalty. In contrast to Xu et al. (2026), LOCAL optimizes the SDO to remove the additional offset-induced penalty rather than characterize an additional regularization term, retaining the original PMD target whenever exact fitting is possible.

**Natural Policy Gradient.** NPG preconditions the policy gradient with the inverse Fisher information matrix in parameter space (Kakade 2001). Agarwal et al. (2021) establish global convergence guarantees for tabular softmax policies and analyze NPG under function approximation. Cen et al. (2022) establish linear convergence of entropy-regularized tabular NPG and robustness to policy evaluation errors. For log-linear policies, Cayci et al. (2024) prove convergence up to function approximation error. Practical implementations seek to reduce the cost of computing NPG updates. TRPO uses Fisher-vector products and conjugate gradients (Schulman et al. 2015), while ACKTR uses Kronecker-factored curvature approximations (Wu et al. 2017). RAT transforms advantages to estimate NPG using standard backpropagation (Sun 2026). REBEL fits log-policy-ratio differences to reward differences between paired responses, with its locally linearized population objective recovering an NPG update under independent old-policy sampling (Gao et al. 2024). *Comparison with NPG methods.* LOCAL provides a bridge between PMD and NPG: it fits PMD-induced logit targets, while its locally linearized population objective recovers an NPG step. Under matched state/action formulations, state distributions, and target updates, the REBEL (Gao et al. 2024) and LOCAL objectives coincide in expectation up to a constant scaling factor. With finite action samples, LOCAL uses an analytically computed optimal SDO in place of REBEL’s sampled-pair estimation and avoids additional rollouts to form action pairs. Our controlled token-level comparison shows lower curvature-estimation error for both exact and Top-$K$ LOCAL than for sampled pairing, even when the paired estimator uses twice as many action samples (Appendix C.7). Beyond this practical difference, LOCAL provides a clear perspective on how the SDO affects the curvature of PMD-target regression under function approximation and how preserving this geometry connects PMD to NPG.

## 6 Conclusion and Discussion

We studied how to realize state-wise mirror-descent updates under function approximation, where target logits are defined only up to a state-dependent offset (SDO). Although this freedom leaves the target policy unchanged, its treatment can affect policy fitting. LOCAL analytically optimizes the SDO to preserve the old policy’s Fisher geometry in logit space. Its local linearization recovers NPG without constructing or inverting Fisher matrix. Our theoretical results bound average regret through realized fitting error and quantify the effect of Top-$K$ approximation. On visual control, LOCAL outperforms strong baselines. In language-model post-training, it performs comparably to PPO and GRPO as a drop-in replacement of the actor loss. Ablations in both domains support the practical importance of optimizing the target-logit representation. Our method also has limitations. First, the theoretical analysis relies on exact advantages, whereas practical training uses noisy estimates. Second, Top-$K$ centering relies on retaining sufficient old-policy probability mass, which may not hold for high-entropy policies. Third, our LLM experiments only replace the actor loss within existing PPO and GRPO pipelines; designing a training procedure around LOCAL is left to future work.

## Acknowledgements

This work was supported in part by the Engineering and Physical Sciences Research Council (EPSRC) through the [AI Hub in Generative Models](https://www.genai.ac.uk/) [grant number EP/Y028805/1], and by an EPSRC Doctoral Landscape Award (DLA) from UK Research and Innovation (UKRI). We would like to also acknowledge the assistance given by Research IT and the use of the Computational Shared Facility (CSF3) at The University of Manchester.

## References

Abdolmaleki, Abbas, Jost Tobias Springenberg, Yuval Tassa, Rémi Munos, Nicolas Heess, and Martin A. Riedmiller. 2018. “Maximum a Posteriori Policy Optimisation.” *6th International Conference on Learning Representations, ICLR 2018, Vancouver, BC, Canada, April 30 - May 3, 2018, Conference Track Proceedings*. <https://openreview.net/forum?id=S1ANxQW0b>.

Agarwal, Alekh, Sham M. Kakade, Jason D. Lee, and Gaurav Mahajan. 2021. “On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift.” *J. Mach. Learn. Res.* 22: 98:1–76. <https://jmlr.org/papers/v22/19-736.html>.

Alfano, Carlo, Rui Yuan, and Patrick Rebeschini. 2023. “A Novel Framework for Policy Mirror Descent with General Parameterization and Linear Convergence.” In *Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023*, edited by Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine. <http://papers.nips.cc/paper_files/paper/2023/hash/61a9278dfef5f871b5e472389f8d6fa1-Abstract-Conference.html>.

Bai, Yuntao, Andy Jones, Kamal Ndousse, et al. 2022. “Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback.” *CoRR* abs/2204.05862. <https://doi.org/10.48550/ARXIV.2204.05862>.

Bellemare, M. G., Y. Naddaf, J. Veness, and M. Bowling. 2013. “The Arcade Learning Environment: An Evaluation Platform for General Agents.” *Journal of Artificial Intelligence Research* 47: 253–79. <https://doi.org/10.1613/jair.3912>.

Cayci, Semih, Niao He, and R. Srikant. 2024. “Convergence of Entropy-Regularized Natural Policy Gradient with Linear Function Approximation.” *SIAM J. Optim.* 34 (3): 2729–55. <https://doi.org/10.1137/22M1540156>.

Cen, Shicong, Chen Cheng, Yuxin Chen, Yuting Wei, and Yuejie Chi. 2022. “Fast Global Convergence of Natural Policy Gradient Methods with Entropy Regularization.” *Oper. Res.* 70 (4): 2563–78. <https://doi.org/10.1287/OPRE.2021.2151>.

Cobbe, Karl, Christopher Hesse, Jacob Hilton, and John Schulman. 2020. *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. <https://arxiv.org/abs/1912.01588>.

Cobbe, Karl, Vineet Kosaraju, Mohammad Bavarian, et al. 2021. “Training Verifiers to Solve Math Word Problems.” *CoRR* abs/2110.14168. <https://arxiv.org/abs/2110.14168>.

Espeholt, Lasse, Hubert Soyer, Rémi Munos, et al. 2018. “IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.” In *Proceedings of the 35th International Conference on Machine Learning, ICML 2018, Stockholmsmässan, Stockholm, Sweden, July 10-15, 2018*, edited by Jennifer G. Dy and Andreas Krause, vol. 80. Proceedings of Machine Learning Research. PMLR. <http://proceedings.mlr.press/v80/espeholt18a.html>.

Gao, Zhaolin, Jonathan Daniel Chang, Wenhao Zhan, et al. 2024. “REBEL: Reinforcement Learning via Regressing Relative Rewards.” *The Thirty-Eighth Annual Conference on Neural Information Processing Systems*. <https://openreview.net/forum?id=yxjWAJzUyV>.

Geist, Matthieu, Bruno Scherrer, and Olivier Pietquin. 2019. “A Theory of Regularized Markov Decision Processes.” In *Proceedings of the 36th International Conference on Machine Learning*, edited by Kamalika Chaudhuri and Ruslan Salakhutdinov, vol. 97. Proceedings of Machine Learning Research. PMLR. <https://proceedings.mlr.press/v97/geist19a.html>.

Hendrycks, Dan, Collin Burns, Saurav Kadavath, et al. 2021. “Measuring Mathematical Problem Solving with the MATH Dataset.” In *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1, NeurIPS Datasets and Benchmarks 2021, December 2021, Virtual*, edited by Joaquin Vanschoren and Sai-Kit Yeung. <https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/be83ab3ecd0db773eb2dc1b0a17836a1-Abstract-round2.html>.

Huang, Shengyi, Rousslan Fernand Julien Dossa, Chang Ye, et al. 2022. “CleanRL: High-Quality Single-File Implementations of Deep Reinforcement Learning Algorithms.” *Journal of Machine Learning Research* 23 (274): 1–18. <https://jmlr.org/papers/v23/21-1342.html>.

Kakade, Sham M. 2001. “A Natural Policy Gradient.” In *Advances in Neural Information Processing Systems 14 \[Neural Information Processing Systems: Natural and Synthetic, NIPS 2001, December 3-8, 2001, Vancouver, British Columbia, Canada\]*, edited by Thomas G. Dietterich, Suzanna Becker, and Zoubin Ghahramani. MIT Press. <https://proceedings.neurips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html>.

Kakade, Sham M., and John Langford. 2002. “Approximately Optimal Approximate Reinforcement Learning.” In *Machine Learning, Proceedings of the Nineteenth International Conference (ICML 2002), University of New South Wales, Sydney, Australia, July 8-12, 2002*, edited by Claude Sammut and Achim G. Hoffmann. Morgan Kaufmann.

Lan, Guanghui. 2023. “Policy Mirror Descent for Reinforcement Learning: Linear Convergence, New Sampling Complexity, and Generalized Problem Classes.” *Math. Program.* 198 (1): 1059–106. <https://doi.org/10.1007/S10107-022-01816-5>.

Le, Hung, Thommen Karimpanal George, Majid Abdolshah, et al. 2022. “Learning to Constrain Policy Optimization with Virtual Trust Region.” *Advances in Neural Information Processing Systems* 35: 12775–86. <https://doi.org/10.52202/068431-0928>.

Lightman, Hunter, Vineet Kosaraju, Yuri Burda, et al. 2024. “Let’s Verify Step by Step.” *The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024*. <https://openreview.net/forum?id=v8L0pN6EOi>.

Mirzadeh, Iman, Keivan Alizadeh, Hooman Shahrokhi, Oncel Tuzel, Samy Bengio, and Mehrdad Farajtabar. 2025. “GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models.” *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. <https://openreview.net/forum?id=AjXkRZIvjB>.

Mnih, Volodymyr, Koray Kavukcuoglu, David Silver, et al. 2015. “Human-Level Control Through Deep Reinforcement Learning.” *Nat.* 518 (7540): 529–33. <https://doi.org/10.1038/NATURE14236>.

Rein, David, Betty Li Hou, Asa Cooper Stickland, et al. 2023. “GPQA: A Graduate-Level Google-Proof q&a Benchmark.” *CoRR* abs/2311.12022. <https://doi.org/10.48550/ARXIV.2311.12022>.

Schulman, John, Sergey Levine, Pieter Abbeel, Michael Jordan, and Philipp Moritz. 2015. “Trust Region Policy Optimization.” In *Proceedings of the 32nd International Conference on Machine Learning*, edited by Francis Bach and David Blei, vol. 37. Proceedings of Machine Learning Research. PMLR. <https://proceedings.mlr.press/v37/schulman15.html>.

Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. “Proximal Policy Optimization Algorithms.” *CoRR* abs/1707.06347. <http://arxiv.org/abs/1707.06347>.

Shao, Zhihong, Peiyi Wang, Qihao Zhu, et al. 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. <https://arxiv.org/abs/2402.03300>.

Sheng, Guangming, Chi Zhang, Zilingfeng Ye, et al. 2024. “HybridFlow: A Flexible and Efficient RLHF Framework.” *arXiv Preprint arXiv: 2409.19256*.

Sherman, Uri, Tomer Koren, and Yishay Mansour. 2025. “Convergence of Policy Mirror Descent Beyond Compatible Function Approximation.” In *Proceedings of the 42nd International Conference on Machine Learning*, edited by Aarti Singh, Maryam Fazel, Daniel Hsu, et al., vol. 267. Proceedings of Machine Learning Research. PMLR. <https://proceedings.mlr.press/v267/sherman25a.html>.

Song, H. Francis, Abbas Abdolmaleki, Jost Tobias Springenberg, et al. 2020. “V-MPO: On-Policy Maximum a Posteriori Policy Optimization for Discrete and Continuous Control.” *8th International Conference on Learning Representations, ICLR 2020, Addis Ababa, Ethiopia, April 26-30, 2020*. <https://openreview.net/forum?id=SylOlp4FvH>.

Sun, Mingfei. 2026. “Randomized Advantage Transformation (RAT): Computing Natural Policy Gradients via Direct Backpropagation.” *Forty-Third International Conference on Machine Learning*. <https://openreview.net/forum?id=oVtiySvpXz>.

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning - an Introduction, 2nd Edition*. MIT Press. <http://www.incompleteideas.net/book/the-book-2nd.html>.

Sutton, Richard S, David McAllester, Satinder Singh, and Yishay Mansour. 1999. “Policy Gradient Methods for Reinforcement Learning with Function Approximation.” In *Advances in Neural Information Processing Systems*, edited by S. Solla, T. Leen, and K. Müller, vol. 12. MIT Press. <https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf>.

Team, Llama. 2024. “The Llama 3 Herd of Models.” *CoRR* abs/2407.21783. <https://doi.org/10.48550/ARXIV.2407.21783>.

Tomar, Manan, Lior Shani, Yonathan Efroni, and Mohammad Ghavamzadeh. 2022. “Mirror Descent Policy Optimization.” *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. <https://openreview.net/forum?id=aBO5SvgSt1>.

Wang, Yubo, Xueguang Ma, Ge Zhang, et al. 2024. *MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark*. <https://arxiv.org/abs/2406.01574>.

Wu, Yuhuai, Elman Mansimov, Roger Grosse, Shun Liao, and Jimmy Ba. 2017. “Scalable Trust-Region Method for Deep Reinforcement Learning Using Kronecker-Factored Approximation.” *Advances in Neural Information Processing Systems*, 5279–88.

Xiao, Lin. 2022. “On the Convergence Rates of Policy Gradient Methods.” *Journal of Machine Learning Research* 23 (282): 1–36. <http://jmlr.org/papers/v23/22-0056.html>.

Xu, Zhenghao, Qin Lu, Changlong Yu, and Tuo Zhao. 2026. “Approximation of Log-Partition Function in Policy Mirror Descent Induces Implicit Regularization for LLM Post-Training.” *Forty-Third International Conference on Machine Learning*. <https://openreview.net/forum?id=WPFVuJDDqc>.

Yang, An, Baosong Yang, Beichen Zhang, et al. 2024. “Qwen2.5 Technical Report.” *CoRR* abs/2412.15115. <https://doi.org/10.48550/ARXIV.2412.15115>.

Yang, An, Beichen Zhang, Binyuan Hui, et al. 2024. “Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement.” *CoRR* abs/2409.12122. <https://doi.org/10.48550/ARXIV.2409.12122>.

Yang, Zhilin, Peng Qi, Saizheng Zhang, et al. 2018. “HotpotQA: A Dataset for Diverse, Explainable Multi-Hop Question Answering.” In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, Brussels, Belgium, October 31 - November 4, 2018*, edited by Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun’ichi Tsujii. Association for Computational Linguistics. <https://doi.org/10.18653/V1/D18-1259>.

Yuan, Rui, Simon Shaolei Du, Robert M. Gower, Alessandro Lazaric, and Lin Xiao. 2023. “Linear Convergence of Natural Policy Gradient Methods with Log-Linear Policies.” *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. <https://openreview.net/forum?id=-z9hdsyUwVQ>.

Zhan, Wenhao, Shicong Cen, Baihe Huang, Yuxin Chen, Jason D. Lee, and Yuejie Chi. 2023. “Policy Mirror Descent for Regularized Reinforcement Learning: A Generalized Framework with Linear Convergence.” *SIAM J. Optim.* 33 (2): 1061–91. <https://doi.org/10.1137/21M1456789>.

## A Theoretical Setup and Proofs

### A.1 Markov Decision Processes and Performance Difference

We consider a discounted Markov decision process $M=(\mathcal S,\mathcal A,P,r,\gamma,\rho_0)$, where $\mathcal S$ is a finite state space, $\mathcal A$ is a finite action space, $P(s'| s,a)$ is the transition kernel, $r:\mathcal S\times\mathcal A\to\mathbb R, |r(s,a)| \leq R_{\max}, \forall s\in \mathcal{S}, a\in \mathcal A$ is a bounded reward function, $\gamma\in(0,1)$ is the discount factor, and $\rho_0$ is the initial state distribution. A stationary policy is a map $\pi:\mathcal S\to\Delta(\mathcal A)$, where $\Delta(\mathcal A)$ denotes the probability simplex over $\mathcal A$. Starting from $s_0\sim\rho_0$, the agent samples $a_t\sim\pi(\cdot| s_t)$ and $s_{t+1}\sim P(\cdot| s_t,a_t)$. The objective is to maximize the expected discounted return $J(\pi) = \mathbb E_{\pi} \left[ \sum_{t=0}^{\infty} \gamma^t r(s_t,a_t) \right]$. For a policy $\pi$, we define the normalized discounted state visitation distribution as $d_{\rho_0}^{\pi}(s) = (1-\gamma) \sum_{t=0}^{\infty} \gamma^t \Pr^\pi(s_t=s| s_0\sim\rho_0)$. Let $V^\pi$ and $Q^\pi$ denote the standard value and action-value functions (Sutton and Barto 2018)

$$
\begin{align}
V^\pi(s)&=\mathbb E_\pi\left[\sum_{t=0}^{\infty}\gamma^t r(s_t,a_t)\,\middle|\,s_0=s\right], \tag{15} \\
Q^\pi(s,a)&=r(s,a)+\gamma\mathbb E_{s'\sim P(\cdot| s,a)}[V^\pi(s')] \tag{16}
\end{align}
$$

Define the advantage as $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$, which satisfies $\mathbb{E}_{a\sim\pi(\cdot| s)} \left[ A^\pi(s,a) \right] = 0, \forall s\in\mathcal S$. For any two policies $\pi$ and $\pi'$, the performance-difference identity (Kakade and Langford 2002) gives

$$
J(\pi')-J(\pi) = \frac{1}{1-\gamma} \mathbb E_{ s\sim d_{\rho_0}^{\pi'}, a\sim\pi'(\cdot| s) } \left[ A^\pi(s,a) \right]. \tag{17}
$$

### A.2 Proof of Proposition 1

*Proof.* Fix a state $s$ and a candidate logit function $\boldsymbol{z}\in\mathcal Z$. Define the uncentered logit residual

$$
\boldsymbol{r}_k^s(\boldsymbol{z}) = \left( r_k^s(a;\boldsymbol{z}) \right)_{a\in\mathcal A} = \boldsymbol{z}^s - \boldsymbol{z}_k^s - \eta A^{\pi_k}(s,\cdot). \tag{18}
$$

For this fixed state, the part of Equation (3) that depends on the SDO $c(s)$ is

$$
\ell_s\left(c(s)\right) = \frac{1}{2} \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ \left( r_k^s(a;\boldsymbol{z})-c(s) \right)^2 \right]. \tag{19}
$$

Differentiating with respect to $c(s)$ gives

$$
\frac{ \partial\ell_s\left(c(s)\right) }{ \partial c(s) } = \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ c(s)-r_k^s(a;\boldsymbol{z}) \right] = c(s) - \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ r_k^s(a;\boldsymbol{z}) \right]. \tag{20}
$$

The second derivative is $\frac{ \partial^2\ell_s\left(c(s)\right) }{ \partial c(s)^2 } = 1,$

so the objective is strictly convex in $c(s)$. Its unique minimizer is therefore

$$
c_{\boldsymbol{z}}^\star(s) = \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ r_k^s(a;\boldsymbol{z}) \right] = \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ z^s(a) - z_k^s(a) - \eta A^{\pi_k}(s,a) \right]. \tag{21}
$$

Then, write the optimal SDO as

$$
c_{\boldsymbol{z}}^\star(s) = {\boldsymbol{\pi}_k^s}^\top \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{22}
$$

It follows that

$$
\boldsymbol{r}_k^s(\boldsymbol{z}) - c_{\boldsymbol{z}}^\star(s)\boldsymbol{1} = \boldsymbol{r}_k^s(\boldsymbol{z}) - \boldsymbol{1} {\boldsymbol{\pi}_k^s}^\top \boldsymbol{r}_k^s(\boldsymbol{z}) = \left( \boldsymbol{I} - \boldsymbol{1} {\boldsymbol{\pi}_k^s}^\top \right) \boldsymbol{r}_k^s(\boldsymbol{z}) \tag{23}
$$

By the state-wise centering property of the advantage, ${\boldsymbol{\pi}_k^s}^\top A^{\pi_k}(s,\cdot) = 0,$

$$
\left( \boldsymbol{I} - \boldsymbol{1} {\boldsymbol{\pi}_k^s}^\top \right) A^{\pi_k}(s,\cdot) = A^{\pi_k}(s,\cdot). \tag{24}
$$

Substituting the definition of $\boldsymbol{r}_k^s(\boldsymbol{z})$ into Equation (23) consequently gives

$$
\begin{aligned}
& \boldsymbol{z}^s - \boldsymbol{z}_k^s - \eta A^{\pi_k}(s,\cdot) - c_{\boldsymbol{z}}^\star(s)\boldsymbol{1} \\
&= \boldsymbol{z}^s - \boldsymbol{z}_k^s - \eta A^{\pi_k}(s,\cdot) - \mathbb E_{a\sim\pi_k(\cdot| s)} \left[ z^s(a) - z_k^s(a) - \eta A^{\pi_k}(s,a) \right] \boldsymbol{1} \\
&= \boldsymbol{z}^s - \boldsymbol{z}_k^s -\mathbb E_{a\sim\pi_k(\cdot| s)} \left[ z^s(a) - z_k^s(a) \right]\boldsymbol{1} - \eta A^{\pi_k}(s,\cdot).
\end{aligned} \tag{25}
$$

This proves the proposition. ∎

### A.3 Proof of Proposition 2

*Proof.* Fix a state $s$ and an arbitrary candidate logit function $\boldsymbol{z}\in\mathcal Z$. Recall the exact logit residual

$$
\boldsymbol{r}_k^s(\boldsymbol{z}) = \left( r_k^s(a;\boldsymbol{z}) \right)_{a\in\mathcal A} = \boldsymbol{z}^s - \boldsymbol{z}_k^s - \eta A^{\pi_k}(s,\cdot). \tag{26}
$$

For any SDO $c(s)\in\mathbb R$, the state-wise least-squares objective is

$$
\frac{1}{2} \mathbb E_{ a\sim\pi_k(\cdot| s) } \left[ \left( r_k^s(a;\boldsymbol{z}) - c(s) \right)^2 \right] = \frac{1}{2} \left( \boldsymbol{r}_k^s(\boldsymbol{z}) - c(s)\boldsymbol{1} \right)^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \left( \boldsymbol{r}_k^s(\boldsymbol{z}) - c(s)\boldsymbol{1} \right). \tag{27}
$$

For the optimal SDO, differentiating Equation (27) with respect to $c(s)$ gives

$$
0 = - \boldsymbol{1}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \left( \boldsymbol{r}_k^s(\boldsymbol{z}) - c(s)\boldsymbol{1} \right) = - {\boldsymbol{\pi}_k^s}^\top \boldsymbol{r}_k^s(\boldsymbol{z}) + c(s), \tag{28}
$$

where

$$
\boldsymbol{1}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{1} = \sum_{a\in\mathcal A} \pi_k(a| s) = 1. \tag{29}
$$

Therefore, the optimal SDO is

$$
c_{\boldsymbol{z}}^\star(s) = {\boldsymbol{\pi}_k^s}^\top \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{30}
$$

Substituting Equation (30) into Equation (27) yields

$$
\begin{aligned}
\frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{r}_k^s(\boldsymbol{z}) - \frac{1}{2} \left( {\boldsymbol{\pi}_k^s}^\top \boldsymbol{r}_k^s(\boldsymbol{z}) \right)^2 &= \frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \left[ \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) - \boldsymbol{\pi}_k^s {\boldsymbol{\pi}_k^s}^\top \right] \boldsymbol{r}_k^s(\boldsymbol{z}) \\
&= \frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \boldsymbol{F}_s \boldsymbol{r}_k^s(\boldsymbol{z}).
\end{aligned} \tag{31}
$$

This proves optimal SDO geometry in Equation (7).

For the zero offset, setting $c(s)=0$ in Equation (27) gives

$$
\frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{32}
$$

Using

$$
\operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) = \boldsymbol{F}_s + \boldsymbol{\pi}_k^s {\boldsymbol{\pi}_k^s}^\top, \tag{33}
$$

we obtain

$$
\frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \left[ \boldsymbol{F}_s + \boldsymbol{\pi}_k^s {\boldsymbol{\pi}_k^s}^\top \right] \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{34}
$$

This proves zero offset geometry in Equation (7).

For uniform centering, define $\boldsymbol{C}_{\mathrm{uniform}} = \boldsymbol{I} - \frac{1}{|\mathcal A|} \boldsymbol{1}\boldsymbol{1}^\top.$ The uniform centering is

$$
c_{\mathrm{uniform}}(s) = \frac{1}{|\mathcal A|} \sum_{a\in\mathcal A} r_k^s(a;\boldsymbol{z}). \tag{35}
$$

Consequently,

$$
\boldsymbol{r}_k^s(\boldsymbol{z}) - c_{\mathrm{uniform}}(s)\boldsymbol{1} = \boldsymbol{C}_{\mathrm{uniform}} \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{36}
$$

The corresponding state-wise objective is

$$
\frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \boldsymbol{C}_{\mathrm{uniform}}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{C}_{\mathrm{uniform}} \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{37}
$$

Because $\boldsymbol{C}_{\mathrm{uniform}}$ is symmetric, direct expansion gives

$$
\begin{aligned}
& \boldsymbol{C}_{\mathrm{uniform}}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{C}_{\mathrm{uniform}} = \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) - \boldsymbol{\pi}_k^s \frac{\boldsymbol{1}^\top}{|\mathcal A|} - \frac{\boldsymbol{1}}{|\mathcal A|} {\boldsymbol{\pi}_k^s}^\top + \frac{1}{|\mathcal A|^2} \boldsymbol{1}\boldsymbol{1}^\top.
\end{aligned} \tag{38}
$$

On the other hand,

$$
\begin{aligned}
& \boldsymbol{F}_s + \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right) \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right)^\top \\
&= \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) - \boldsymbol{\pi}_k^s {\boldsymbol{\pi}_k^s}^\top + \boldsymbol{\pi}_k^s {\boldsymbol{\pi}_k^s}^\top - \boldsymbol{\pi}_k^s \frac{\boldsymbol{1}^\top}{|\mathcal A|} - \frac{\boldsymbol{1}}{|\mathcal A|} {\boldsymbol{\pi}_k^s}^\top + \frac{1}{|\mathcal A|^2} \boldsymbol{1}\boldsymbol{1}^\top \\
&= \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) - \boldsymbol{\pi}_k^s \frac{\boldsymbol{1}^\top}{|\mathcal A|} - \frac{\boldsymbol{1}}{|\mathcal A|} {\boldsymbol{\pi}_k^s}^\top + \frac{1}{|\mathcal A|^2} \boldsymbol{1}\boldsymbol{1}^\top.
\end{aligned} \tag{39}
$$

Comparing this expression with Equation (38), we obtain

$$
\boldsymbol{C}_{\mathrm{uniform}}^\top \operatorname{diag} \left( \boldsymbol{\pi}_k^s \right) \boldsymbol{C}_{\mathrm{uniform}} = \boldsymbol{F}_s + \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right) \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right)^\top. \tag{40}
$$

Substituting this identity into Equation (37) yields

$$
\frac{1}{2} {\boldsymbol{r}_k^s(\boldsymbol{z})}^\top \left[ \boldsymbol{F}_s + \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right) \left( \boldsymbol{\pi}_k^s - \frac{1}{|\mathcal A|}\boldsymbol{1} \right)^\top \right] \boldsymbol{r}_k^s(\boldsymbol{z}). \tag{41}
$$

This proves uniform centering geometry in Equation (7). ∎

### A.4 Proof of Theorem 1

**Intermediate Lemma** To prove Theorem 1, we need the following lemma:

**Lemma 2** (General offset regret inequality). Suppose that Assumption 1 holds. Let $D_0\coloneqq\mathbb E_{s\sim d^\star}\left[D_{\mathrm{KL}}\left(\boldsymbol{\pi}^{s,\star}\Vert\boldsymbol{\pi}_0^s\right)\right] \in (0, \infty).$ Recall the bounded reward $|r(s,a)|\leq R_{\max}, \forall s\in \mathcal S, a\in \mathcal A,$ define the advantage bound $|A^{\pi_k}(s,a)|\leq B_A= \frac{2R_{\max}}{1-\gamma},\forall k,s,a$. For any measurable SDOs $c_k:\mathcal S\rightarrow\mathbb R$ with finite $L_2(\mu_k)$ residuals and any fixed $\eta>0$,

$$
\begin{aligned}
\frac{1}{T}\sum_{k=0}^{T-1}\left(J(\pi^\star)-J(\pi_k)\right) &\leq\frac{D_0}{(1-\gamma)\eta T}+\frac{\eta B_A^2}{2(1-\gamma)} +\frac{2\sqrt{C_\mu}}{1-\gamma}\varepsilon_{c,T}.
\end{aligned} \tag{42}
$$

*Proof.* Recall Equation (10), the definition of $\varepsilon_{k,c_k}^s(a)$ gives

$$
z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)=\eta\left(A^{\pi_k}(s,a)+\varepsilon_{k,c_k}^s(a)\right)+c_k(s). \tag{43}
$$

Because $c_k(s)$ is action independent, it cancels under softmax normalization. Hence

$$
\pi_{k+1}(a| s)=\frac{\pi_k(a| s)\exp\left(\eta[A^{\pi_k}(s,a)+\varepsilon_{k,c_k}^s(a)]\right)}{Z_{k,c_k}(s)}, \tag{44}
$$

where

$$
Z_{k,c_k}(s)\coloneqq\mathbb E_{a\sim\pi_k(\cdot| s)}\left[\exp\left(\eta[A^{\pi_k}(s,a)+\varepsilon_{k,c_k}^s(a)]\right)\right]. \tag{45}
$$

Also define $Z_k^A(s)\coloneqq\mathbb E_{a\sim\pi_k(\cdot| s)}[\exp(\eta A^{\pi_k}(s,a))]$. Comparing Equation (44) with the ideal advantage-tilted policy gives

$$
\log Z_{k,c_k}(s)\leq\log Z_k^A(s)+\eta\mathbb E_{a\sim\pi_{k+1}(\cdot| s)}\left[\varepsilon_{k,c_k}^s(a)\right]. \tag{46}
$$

Since the exact advantage has zero mean under $\pi_k(\cdot| s)$ and is bounded by $B_A$, Hoeffding’s lemma yields

$$
\log Z_k^A(s)\leq\frac{\eta^2B_A^2}{2}. \tag{47}
$$

Taking expectation of the log ratio in Equation (44) under $\pi^\star(\cdot| s)$ and applying Equations (46) to (47) gives

$$
\begin{aligned}
\mathbb E_{a\sim\pi^\star(\cdot| s)}\left[A^{\pi_k}(s,a)\right] &\leq\frac{1}{\eta}\left[D_{\mathrm{KL}}(\boldsymbol{\pi}^{s,\star}\Vert\boldsymbol{\pi}_k^s)-D_{\mathrm{KL}}(\boldsymbol{\pi}^{s,\star}\Vert\boldsymbol{\pi}_{k+1}^s)\right]+\frac{\eta B_A^2}{2} \\
&\quad+\mathbb E_{a\sim\pi_{k+1}(\cdot| s)}\left[\varepsilon_{k,c_k}^s(a)\right]-\mathbb E_{a\sim\pi^\star(\cdot| s)}\left[\varepsilon_{k,c_k}^s(a)\right].
\end{aligned} \tag{48}
$$

By the performance-difference identity, the last two expectations in Equation (48) are integrated over $d^\star$. Assumption 1 and Cauchy–Schwarz imply

$$
\begin{aligned}
\left|\mathbb E_{s\sim d^\star,\,a\sim\pi_{k+1}(\cdot| s)}\left[\varepsilon_{k,c_k}^s(a)\right]\right| &\leq\sqrt{C_\mu}\left\{\mathbb E_{(s,a)\sim\mu_k}\left[\left(\varepsilon_{k,c_k}^s(a)\right)^2\right]\right\}^{1/2}, \\
\left|\mathbb E_{s\sim d^\star,\,a\sim\pi^\star(\cdot| s)}\left[\varepsilon_{k,c_k}^s(a)\right]\right| &\leq\sqrt{C_\mu}\left\{\mathbb E_{(s,a)\sim\mu_k}\left[\left(\varepsilon_{k,c_k}^s(a)\right)^2\right]\right\}^{1/2}.
\end{aligned} \tag{49}
$$

Summing Equation (48) over $k$, telescoping the KL terms, using Equation (49), and applying Cauchy–Schwarz across iterations prove Equation (42). ∎

**Proof of Theorem 1**

*Proof.* Apply Lemma 2 with $c_k(s)=c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)$. The root-mean-square residual in Equation (42) is $\varepsilon_T$ by Equation (11). With $\eta=\sqrt{2D_0/(B_A^2T)}$,

$$
\frac{D_0}{(1-\gamma)\eta T}+\frac{\eta B_A^2}{2(1-\gamma)}=\frac{B_A\sqrt{2D_0}}{(1-\gamma)\sqrt{T}}, \tag{50}
$$

which proves the first inequality in Equation (12).

Proposition 1 and exact advantage centering imply

$$
\mathbb E_{a\sim\pi_k(\cdot| s)}\left[\varepsilon_k^s(a)\right]=0. \tag{51}
$$

For any alternative SDO,

$$
\varepsilon_{k,c_k}^s(a)=\varepsilon_k^s(a)+\frac{c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)-c_k(s)}{\eta}. \tag{52}
$$

Expanding the square in Equation (52), using Equation (51), and averaging over states and iterations prove Equation (12). Hence $\varepsilon_{c,T}\geq\varepsilon_T$. ∎

### A.5 Proof of Corollary 1

Throughout, $\mathcal L_k$, $\mathcal L_k^{c}$, $c_{\boldsymbol{z}}^\star$, and $\boldsymbol{z}_{k+1}^{c}$ are evaluated at the current logits $\boldsymbol{z}_k\in\mathcal Z$, and the minima defining $\boldsymbol{z}_{k+1}^{c}$ are assumed to be attained.

**Intermediate Lemma**

**Lemma 3** (SDO-rule decomposition). For every $\boldsymbol{z}_k,\boldsymbol{z}\in\mathcal Z$ and every SDO rule $c$,

$$
\mathcal L_k^{c}(\boldsymbol{z}) = \mathcal L_k(\boldsymbol{z}) + \frac{1}{2} \mathbb E_{s\sim d_k} \left[ \left( c_{\boldsymbol{z}}^\star(s)-c_{\boldsymbol{z}}(s) \right)^2 \right]. \tag{53}
$$

*Proof.* Fix a state $s$ and write $r(a)=r_k^s(a;\boldsymbol{z})$, $c^\star=c_{\boldsymbol{z}}^\star(s)$, and $c=c_{\boldsymbol{z}}(s)$. Since both offsets are action independent,

$$
\mathbb E_{a\sim\pi_k(\cdot| s)}\left[\left(r(a)-c\right)^2\right] = \mathbb E_{a\sim\pi_k(\cdot| s)}\left[\left(r(a)-c^\star\right)^2\right] +2\left(c^\star-c\right)\mathbb E_{a\sim\pi_k(\cdot| s)}\left[r(a)-c^\star\right] +\left(c^\star-c\right)^2. \tag{54}
$$

By Proposition 1, $c^\star=\mathbb E_{a\sim\pi_k(\cdot| s)}[r(a)]$, so the cross term vanishes. Taking expectation over $s\sim d_k$ and multiplying by $\frac{1}{2}$ proves the lemma. ∎

For $c_{\boldsymbol{z}}\equiv0$, the additional term is $\frac{1}{2}\mathbb E_{s\sim d_k}[({\boldsymbol{\pi}_k^s}^\top\boldsymbol{r}_k^s(\boldsymbol{z}))^2]$, and for uniform centering it is $\frac{1}{2}\mathbb E_{s\sim d_k}[((\boldsymbol{\pi}_k^s-|\mathcal A|^{-1}\boldsymbol{1})^\top\boldsymbol{r}_k^s(\boldsymbol{z}))^2]$, which recover the zero-offset and uniform-centering geometries in Proposition 2.

**Proof of Corollary 1**

*Proof.* *Ordering of the uniform errors.* Fix $\boldsymbol{z}_k\in\mathcal Z$. Because $\mathcal L_k^{c^\star}=\mathcal L_k$, the update $\boldsymbol{z}_{k+1}^{c^\star}$ minimizes $\mathcal L_k$ over $\mathcal Z$. Since the additional term in Equation (53) is nonnegative,

$$
\mathcal L_k\big(\boldsymbol{z}_{k+1}^{c^\star}\big) \leq \mathcal L_k\big(\boldsymbol{z}_{k+1}^{c}\big) \leq \mathcal L_k^{c}\big(\boldsymbol{z}_{k+1}^{c}\big). \tag{55}
$$

Multiplying by $2/\eta^2$ and taking the supremum over $\boldsymbol{z}_k\in\mathcal Z$ gives $\bar\varepsilon(c^\star)\leq\bar\varepsilon(c)\leq\bar\varepsilon_{c}(c)$.

*Regret bound.* Fix an SDO rule $c$. Its logit sequence lies in $\mathcal Z$, so Assumption 1 holds along it with constant $C_\mu$. Apply Lemma 2 to $\{\pi_k^c\}_{k=0}^{T-1}$ with $c_k(s)=c_{\boldsymbol{z}_{k+1}^{c}}^\star(s)$. As in the proof of Theorem 1, the residual term equals $\varepsilon_T^c$, where $\mathcal L_k$ is evaluated along this sequence and

$$
\left(\varepsilon_T^c\right)^2 = \frac{2}{\eta^2T}\sum_{k=0}^{T-1}\mathcal L_k\big(\boldsymbol{z}_{k+1}^{c}\big) \leq \bar\varepsilon(c)^2 . \tag{56}
$$

With $\eta=\sqrt{2D_0/(B_A^2T)}$, the first two terms in Equation (42) equal $\mathcal C_1T^{-1/2}$, which proves the regret bound in Equation (13).

*Equality under closure.* Suppose that $c_{\boldsymbol{z}}(s)=c(s)$ does not depend on $\boldsymbol{z}$ and that $\mathcal Z$ is closed under SDOs, i.e., $\boldsymbol{z}+\kappa\boldsymbol{1}\in\mathcal Z$ for all $\boldsymbol{z}\in\mathcal Z$ and $\kappa:\mathcal S\to\mathbb R$. Fix $\boldsymbol{z}_k,\boldsymbol{z}\in\mathcal Z$, let $\kappa(s)\coloneqq c(s)-c_{\boldsymbol{z}}^\star(s)$, and set $\boldsymbol{z}'\coloneqq\boldsymbol{z}+\kappa\boldsymbol{1}$. Then $\boldsymbol{r}_k^s(\boldsymbol{z}')=\boldsymbol{r}_k^s(\boldsymbol{z})+\kappa(s)\boldsymbol{1}$ and $c_{\boldsymbol{z}'}^\star(s)=c_{\boldsymbol{z}}^\star(s)+\kappa(s)=c(s)$, so $\mathcal L_k(\boldsymbol{z}')=\mathcal L_k(\boldsymbol{z})$ and, by Lemma 3, $\mathcal L_k^{c}(\boldsymbol{z}')=\mathcal L_k(\boldsymbol{z})$. Hence $\min_{\boldsymbol{z}\in\mathcal Z}\mathcal L_k^{c}\leq\min_{\boldsymbol{z}\in\mathcal Z}\mathcal L_k$, while Lemma 3 gives the reverse inequality. Therefore Equation (55) holds with equality throughout, and taking the supremum over $\boldsymbol{z}_k\in\mathcal Z$ shows that $\bar\varepsilon(c^\star)=\bar\varepsilon(c)=\bar\varepsilon_{c}(c)$. ∎

### A.6 Theoretical Analysis: Effect of the Top-$K$ approximation

We now analyze the effect of the Top-$K$ approximation. Let $\mathcal T_{k,s}^K$ be the $K$ actions with the largest probabilities under $\pi_k(\cdot| s)$, and define

$$
\alpha_k^K(s)\coloneqq\sum_{a\in\mathcal T_{k,s}^K}\pi_k(a| s), \quad c_k^K(s)\coloneqq \sum_{a\in\mathcal T_{k,s}^K} \frac{\pi_{k}(a| s)}{\alpha_k^K(s)} [z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)]. \tag{57}
$$

Also define the root-mean-square centering error relative to the exact optimal SDO along the same realized sequence by

$$
\Delta_K^2\coloneqq \frac{1}{\eta^2T}\sum_{k=0}^{T-1} \mathbb E_{s\sim d_k} [(c_k^K(s)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s))^2]. \tag{58}
$$

Write the normalized logit-displacement range

$$
\operatorname{rng}_k(s)\coloneqq \max_{a\in\mathcal A} [z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)] - \min_{a\in\mathcal A} [z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)] \tag{59}
$$

Let $\varepsilon_{c^K,T}$ denote the normalized residual $\varepsilon_{c,T}$ evaluated at $c_k=c_k^K$. Then

$$
0\leq\varepsilon_{c^K,T}^2-\varepsilon_T^2=\Delta_K^2 \leq\frac{1}{T}\sum_{k=0}^{T-1}\mathbb E_{s\sim d_k}\left[\left(1-\alpha_k^K(s)\right)^2\left(\frac{\operatorname{rng}_k(s)}{\eta}\right)^2\right]. \tag{60}
$$

Equation (60) shows that the omitted probability mass affects the squared normalized residual through $\left(1-\alpha_k^K(s)\right)^2$. Thus, when the normalized logit-displacement range remains controlled, retaining most of the old-policy probability mass makes the additional Top-$K$ residual small.

**Corollary 2** (Average regret with Top-$K$ approximation). Under the conditions of Theorem 1,

$$
\frac{1}{T}\sum_{k=0}^{T-1}\left(J(\pi^\star)-J(\pi_k)\right) \leq{\mathcal C_1}T^{-\frac{1}{2}}+\mathcal C_2 \sqrt{\varepsilon_T^2+\Delta_K^2}, \tag{61}
$$

where $\mathcal C_1\coloneqq B_A\sqrt{2D_0}/(1-\gamma)$ and $\mathcal C_2\coloneqq 2\sqrt{C_\mu}/(1-\gamma)$.

Therefore, the Top-$K$ approximation leaves the $\mathcal C_1T^{-1/2}$ optimization term unchanged and affects only the approximation term through $\Delta_K^2$.

*Proof.* Fix $k$ and $s$, and write $\Delta z_k^s(a)\coloneqq z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)$. When $\alpha_k^K(s)<1$, define the mean displacement over the omitted actions by

$$
c_k^{\overline K}(s)\coloneqq\sum_{a\notin\mathcal T_{k,s}^K}\frac{\pi_k(a| s)}{1-\alpha_k^K(s)}\Delta z_k^s(a). \tag{62}
$$

The exact optimal SDO satisfies

$$
c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)=\alpha_k^K(s)c_k^K(s)+(1-\alpha_k^K(s))c_k^{\overline K}(s). \tag{63}
$$

Consequently,

$$
\left|c_k^K(s)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s)\right|\leq(1-\alpha_k^K(s))\operatorname{rng}_k(s). \tag{64}
$$

The same inequality holds trivially when $\alpha_k^K(s)=1$. Squaring Equation (64), dividing by $\eta^2$, and averaging over states and iterations prove Equation (60).

Taking $c_k=c_k^K$ gives

$$
\frac{1}{T}\sum_{k=0}^{T-1}\mathbb E_{(s,a)\sim\mu_k}\left[\left(\varepsilon_{k,c_k^K}^s(a)\right)^2\right]=\varepsilon_T^2+\Delta_K^2. \tag{65}
$$

Applying Lemma 2 with $c_k=c_k^K$ and $\eta=\sqrt{2D_0/(B_A^2T)}$ proves Equation (61). ∎

## B Experimental Details

### B.1 Details of the Two-State Illustrative Experiment

**MDP specification.** We use the two-state MDP of Kakade (2001) with states $\mathcal S=\{s_i,s_j\}$ and actions $\mathcal A=\{\mathrm{stay},\mathrm{switch}\}$. The transition and reward functions are summarized in Table 3. The initial-state distribution is concentrated on $s_i$, with $\rho_0=(1,0)^\top$, and the discount factor is $\gamma=0.95$.

**Table 3.** Transition and reward functions of the two-state MDP.

| State | Action | Next state | Reward |
|:---|:---|:---|:---|
| $s_i$ | $\mathrm{stay}$ | $s_i$ | $1$ |
| $s_i$ | $\mathrm{switch}$ | $s_j$ | $0$ |
| $s_j$ | $\mathrm{stay}$ | $s_j$ | $2$ |
| $s_j$ | $\mathrm{switch}$ | $s_i$ | $0$ |

**Policy parameterization and initialization.** We use the shared logit map $g(\boldsymbol{\theta})=\boldsymbol{z}_{\boldsymbol{\theta}}$ and order the action logits as $(\mathrm{switch},\mathrm{stay})$. The switch logit is fixed to zero at both states: $\boldsymbol{z}_{\boldsymbol{\theta}}^{s_i} = \begin{bmatrix} 0\\ \theta_1 \end{bmatrix}, \boldsymbol{z}_{\boldsymbol{\theta}}^{s_j} = \begin{bmatrix} 0\\ \theta_2+\beta\theta_1^2 \end{bmatrix}, \beta=1.$ The stay logit therefore equals the stay-versus-switch log-odds, $z_{\boldsymbol{\theta}}^s(\mathrm{stay}) = \log\frac{\pi_{\boldsymbol{\theta}}(\mathrm{stay}| s)}{\pi_{\boldsymbol{\theta}}(\mathrm{switch}|s)},$ and the action probabilities are $\pi_{\boldsymbol{\theta}}(\mathrm{stay}| s) =\sigma\!\left(z_{\boldsymbol{\theta}}^s(\mathrm{stay})\right), \pi_{\boldsymbol{\theta}}(\mathrm{switch}| s) =1-\sigma\!\left(z_{\boldsymbol{\theta}}^s(\mathrm{stay})\right),$ where $\sigma(u)=(1+\exp(-u))^{-1}$. The Jacobian of the two stay logits with respect to the shared parameters is $\boldsymbol{J}_{\boldsymbol{\theta}} = \frac{\partial}{\partial\boldsymbol{\theta}^\top} \begin{bmatrix} z_{\boldsymbol{\theta}}^{s_i}(\mathrm{stay})\\ z_{\boldsymbol{\theta}}^{s_j}(\mathrm{stay}) \end{bmatrix} = \begin{bmatrix} 1 & 0\\ 2\beta\theta_1 & 1 \end{bmatrix}.$

All methods start from the same stay probabilities, $\pi_{\boldsymbol{\theta}_0}(\mathrm{stay}| s_i)=0.75, \qquad \pi_{\boldsymbol{\theta}_0}(\mathrm{stay}| s_j)=0.25.$ The initial stay logits and parameters are therefore

$$
\begin{bmatrix} z_{\boldsymbol{\theta}_0}^{s_i}(\mathrm{stay})\\ z_{\boldsymbol{\theta}_0}^{s_j}(\mathrm{stay}) \end{bmatrix} = \begin{bmatrix} \log 3\\ -\log 3 \end{bmatrix}, \qquad \boldsymbol{\theta}_0 = \begin{bmatrix} \log 3\\ -\log 3-\beta(\log 3)^2 \end{bmatrix}. \tag{66}
$$

**Exact policy evaluation.** All policy quantities are computed analytically without trajectory sampling. For the current policy $\pi_{\boldsymbol{\theta}_k}$, we construct

$$
[\boldsymbol{P}_{\pi_{\boldsymbol{\theta}_k}}]_{s,s'} =\sum_{a\in\mathcal A}\pi_{\boldsymbol{\theta}_k}(a| s)P(s'| s,a),\quad r_{\pi_{\boldsymbol{\theta}_k}}(s) =\sum_{a\in\mathcal A}\pi_{\boldsymbol{\theta}_k}(a| s)r(s,a). \tag{67}
$$

The value function, action-value function, normalized discounted state-visitation distribution, and return are then evaluated as

$$
\begin{align}
&V^{\pi_{\boldsymbol{\theta}_k}} =(\boldsymbol{I}-\gamma\boldsymbol{P}_{\pi_{\boldsymbol{\theta}_k}})^{-1}r_{\pi_{\boldsymbol{\theta}_k}},\quad Q^{\pi_{\boldsymbol{\theta}_k}}(s,a) =r(s,a)+\gamma\sum_{s'\in\mathcal S}P(s'| s,a)V^{\pi_{\boldsymbol{\theta}_k}}(s'), \tag{68} \\
&\left(d_{\rho_0}^{\pi_{\boldsymbol{\theta}_k}}\right)^\top =(1-\gamma)\rho_0^\top(\boldsymbol{I}-\gamma\boldsymbol{P}_{\pi_{\boldsymbol{\theta}_k}})^{-1}, \qquad J(\pi_{\boldsymbol{\theta}_k}) =\rho_0^\top V^{\pi_{\boldsymbol{\theta}_k}}. \tag{69}
\end{align}
$$

Thus, all reported learning curves are deterministic and do not require averaging over random seeds.

**Common quantities used by the updates.** Each method evaluates the following quantities under its own current policy. Define the action-value difference and state-wise Fisher weight as

$$
\begin{aligned}
\Delta Q^{\pi_{\boldsymbol{\theta}_k}}(s) &=Q^{\pi_{\boldsymbol{\theta}_k}}(s,\mathrm{stay})-Q^{\pi_{\boldsymbol{\theta}_k}}(s,\mathrm{switch}),\, w_{s,k} =d_{\rho_0}^{\pi_{\boldsymbol{\theta}_k}}(s) \pi_{\boldsymbol{\theta}_k}(\mathrm{stay}| s) \pi_{\boldsymbol{\theta}_k}(\mathrm{switch}| s).
\end{aligned} \tag{70}
$$

We collect them into $\Delta\mathbf Q^{\pi_{\boldsymbol{\theta}_k}} = \begin{bmatrix} \Delta Q^{\pi_{\boldsymbol{\theta}_k}}(s_i)\\ \Delta Q^{\pi_{\boldsymbol{\theta}_k}}(s_j) \end{bmatrix}, \boldsymbol{W}_k=\operatorname{diag}(w_{s_i,k},w_{s_j,k}).$ The parameter-space policy-gradient direction, with the global factor $1/(1-\gamma)$ absorbed into the learning rate, is

$$
(1-\gamma)\left.\nabla_{\boldsymbol{\theta}} J(\pi_{\boldsymbol{\theta}})\right|_{\boldsymbol{\theta}=\boldsymbol{\theta}_k} = \boldsymbol{J}_{\boldsymbol{\theta}_k}^\top\boldsymbol{W}_k\Delta\mathbf Q^{\pi_{\boldsymbol{\theta}_k}}. \tag{71}
$$

**Vanilla policy gradient.** Vanilla PG updates the shared parameters using

$$
\boldsymbol{\theta}_{k+1}^{\mathrm{PG}} = \boldsymbol{\theta}_k^{\mathrm{PG}} +\alpha_{\mathrm{PG}} \boldsymbol{J}_{\boldsymbol{\theta}_k^{\mathrm{PG}}}^\top\boldsymbol{W}_k \Delta\mathbf Q^{\pi_{\boldsymbol{\theta}_k^{\mathrm{PG}}}}, \qquad \alpha_{\mathrm{PG}}=0.7. \tag{72}
$$

**Natural policy gradient.** The exact parameter-space Fisher matrix is

$$
\boldsymbol{F}_{\boldsymbol{\theta}_k} = \boldsymbol{J}_{\boldsymbol{\theta}_k}^\top\boldsymbol{W}_k\boldsymbol{J}_{\boldsymbol{\theta}_k}. \tag{73}
$$

NPG uses the damped update

$$
\boldsymbol{\theta}_{k+1}^{\mathrm{NPG}} = \boldsymbol{\theta}_k^{\mathrm{NPG}} +\eta\left(\boldsymbol{F}_{\boldsymbol{\theta}_k^{\mathrm{NPG}}}+\lambda\boldsymbol{I}\right)^{-1} \boldsymbol{J}_{\boldsymbol{\theta}_k^{\mathrm{NPG}}}^\top\boldsymbol{W}_k \Delta\mathbf Q^{\pi_{\boldsymbol{\theta}_k^{\mathrm{NPG}}}}, \tag{74}
$$

where $\eta=0.25$ and $\lambda=10^{-10}$. Both the gradient and Fisher matrix are computed exactly.

**Exact LOCAL.** With the switch logits fixed to zero, the ideal state-wise PMD target is represented by the stay-logit vector

$$
\boldsymbol{t}_k = \begin{bmatrix} z_{\boldsymbol{\theta}_k}^{s_i}(\mathrm{stay})\\ z_{\boldsymbol{\theta}_k}^{s_j}(\mathrm{stay}) \end{bmatrix} +\eta\Delta\mathbf Q^{\pi_{\boldsymbol{\theta}_k}}, \qquad \eta=0.25. \tag{75}
$$

This parameterization can realize any pair of stay logits. Exact LOCAL therefore matches the target using

$$
\theta_{1,k+1}^{\mathrm{exact}} =t_k(s_i), \qquad \theta_{2,k+1}^{\mathrm{exact}} =t_k(s_j)-\beta\left(\theta_{1,k+1}^{\mathrm{exact}}\right)^2. \tag{76}
$$

Thus, the exact curve is obtained from the analytic inverse rather than from running a large number of inner optimization steps.

**Approximate LOCAL.** For binary policies, profiling out the optimal SDO reduces the LOCAL objective to the weighted regression problem

$$
\mathcal L_k(\boldsymbol{\theta}) = \frac12\sum_{s\in\mathcal S} w_{s,k}\left(z_{\boldsymbol{\theta}}^s(\mathrm{stay})-t_k(s)\right)^2. \tag{77}
$$

Both $\boldsymbol{W}_k$ and $\boldsymbol{t}_k$ are fixed at their values under $\pi_{\boldsymbol{\theta}_k}$. Starting from $\boldsymbol{\theta}_k^{(0)}=\boldsymbol{\theta}_k$, each inner full-batch gradient-descent step is

$$
\boldsymbol{\theta}_k^{(m+1)} = \boldsymbol{\theta}_k^{(m)} -\alpha_{\mathrm{inner}} \boldsymbol{J}_{\boldsymbol{\theta}_k^{(m)}}^\top\boldsymbol{W}_k \begin{bmatrix} z_{\boldsymbol{\theta}_k^{(m)}}^{s_i}(\mathrm{stay})-t_k(s_i)\\ z_{\boldsymbol{\theta}_k^{(m)}}^{s_j}(\mathrm{stay})-t_k(s_j) \end{bmatrix}. \tag{78}
$$

where $\alpha_{\mathrm{inner}}$ is the learning rate of the inner loop optimization. After $M\in\{50,200\}$ inner steps, the outer policy parameters are updated as $\boldsymbol{\theta}_{k+1}=\boldsymbol{\theta}_k^{(M)}$.

### B.2 Shared actor-critic implementation for Atari and Procgen

To examine the stability of LOCAL under different neural network architectures, the Atari experiments use the Nature CNN architecture of Mnih et al. (2015), whereas the Procgen experiments use the IMPALA-style ResNet architecture (Espeholt et al. 2018). The raw episodic return in Atari and Procgen is converted into the human-normalized score (Mnih et al. 2015, HNS) and the min–max normalized score (Cobbe et al. 2020). We report the interquartile mean (IQM), arithmetic mean, and median. The IQM averages the middle $50\%$ of the environment-level scores.

**Atari architecture.** For the Atari experiments, all algorithms use the same CNN architecture. Each observation is converted to a grayscale image of size $84\times84$ and stacked over four consecutive frames, resulting in an input tensor of size $4\times84\times84$. The feature extractor consists of three convolutional layers: a $32$-channel $8\times8$ convolution with stride $4$, a $64$-channel $4\times4$ convolution with stride $2$, and a $64$-channel $3\times3$ convolution with stride $1$, with a ReLU activation after each layer. The resulting feature map is flattened to a $3136$-dimensional vector and projected to a shared $512$-dimensional representation through a linear layer followed by ReLU. No additional policy or value MLP is used. The shared representation is directly mapped to the action logits and the scalar value prediction through separate output heads.

**Atari Human-Normalized Score.** For Atari, the raw episodic return is converted into the human-normalized score (Mnih et al. 2015), $\operatorname{HNS} = 100 \times \frac{ R_{\mathrm{agent}}-R_{\mathrm{random}} }{ R_{\mathrm{human}}-R_{\mathrm{random}} },$ where $R_{\mathrm{random}}$ and $R_{\mathrm{human}}$ are the reference scores of random and human policies.

**Procgen architecture.** For the Procgen experiments, all algorithms use the same IMPALA-style residual CNN architecture (Espeholt et al. 2018). Each observation is an RGB image of size $64\times64$ and is stacked over four consecutive frames, resulting in an input tensor of size $12\times64\times64$. The feature extractor consists of three convolutional stages with channel sizes $16$, $32$, and $32$. Each stage begins with a $3\times3$ convolution with stride $1$ and padding $1$, followed by a $3\times3$ max-pooling layer with stride $2$ and two residual blocks. Each residual block contains two $3\times3$ convolutions with stride $1$ and padding $1$, with ReLU activations and an identity skip connection. For a $64\times64$ input, the three stages produce a feature map of size $32\times7\times7$, which is flattened to a $1568$-dimensional vector and projected to a shared $256$-dimensional representation through a linear layer followed by ReLU. No additional policy or value MLP is used. The shared representation is directly mapped to the action logits and the scalar value prediction through separate output heads.

**Procgen Min–Max Normalized Score.** For Procgen, we convert the episodic return into the min–max normalized score: $R_{\mathrm{norm}} = 100 \times \frac{ R_{\mathrm{agent}}-R_{\text{low}} }{ R_{\text{high}}-R_{\text{low}} },$ where $R_{\text{low}}$ and $R_{\text{high}}$ are the per-environment reference constants from Cobbe et al. (2020). For both benchmarks, we report the interquartile mean (IQM), arithmetic mean, and median across environments.

**Experiment Setup.** For each algorithm and environment, we run 5 independent trials with different random seeds on Atari and Procgen, and report the mean performance together with the corresponding variability across seeds. All compared algorithms use the same environment preprocessing, neural-network architecture, rollout collection procedure, and evaluation protocol within each domain. The shared actor–critic implementation of LOCAL is summarized in Algorithm 1.

**Hardware.** Each Atari and Procgen run uses a single NVIDIA L40S GPU.

**Algorithm 1.** Shared actor–critic implementation of LOCAL

**Require:** Initial shared-encoder parameters $\omega_0$, actor-head parameters $\boldsymbol{\theta}_0$, and critic-head parameters $\phi_0$; target-logit scale $\eta$; value coefficient $c_v$; entropy coefficient $c_{\mathrm{ent}}$.

1. **for** $k=0,1,2,\ldots$ **do**

2. Roll out $\pi_{\omega_k,\boldsymbol{\theta}_k}$ to collect $\mathcal D_k=\{(s_i,a_i,r_i,s_i')\}_{i=1}^N$.

3. For every sampled state $s_i$, store the old-policy logits $\boldsymbol{z}_{\omega_k,\boldsymbol{\theta}_k}^{s_i}$, action probabilities $\boldsymbol{\pi}_{\omega_k,\boldsymbol{\theta}_k}^{s_i}$, and value prediction $V_{\omega_k,\phi_k}(s_i)$.

4. Estimate advantages $\{\widehat A_i\}_{i=1}^N$ and value targets $\{\widehat R_i\}_{i=1}^N$ using the stored old-policy value predictions.

5. Initialize the parameters used for fitting as $(\omega,\boldsymbol{\theta},\phi)\gets(\omega_k,\boldsymbol{\theta}_k,\phi_k)$.

6. **for** each minibatch $\mathcal B\subseteq\mathcal D_k$ **do**

7. For every $s_t$ in $\mathcal B$, compute the optimal shift

   $$
   c^\star(s_t;\omega,\boldsymbol{\theta},\omega_k,\boldsymbol{\theta}_k) = \sum_{b\in\mathcal A} \pi_{\omega_k,\boldsymbol{\theta}_k}(b| s_t) \left[ z_{\omega,\boldsymbol{\theta}}^{s_t}(b) - z_{\omega_k,\boldsymbol{\theta}_k}^{s_t}(b) \right].
   $$

8. Compute the actor loss

   $$
   \mathcal L_{\mathrm{actor}} = \frac{1}{2|\mathcal B|} \sum_{t\in\mathcal B} \left[ z_{\omega,\boldsymbol{\theta}}^{s_t}(a_t) - z_{\omega_k,\boldsymbol{\theta}_k}^{s_t}(a_t) - c^\star(s_t;\omega,\boldsymbol{\theta},\omega_k,\boldsymbol{\theta}_k) - \eta\widehat A_t \right]^2.
   $$

9. Compute the critic loss

   $$
   \mathcal L_V = \frac{1}{2|\mathcal B|} \sum_{t\in\mathcal B} \left[ V_{\omega,\phi}(s_t)-\widehat R_t \right]^2.
   $$

10. Compute the minibatch policy entropy

    $$
    \mathcal H_{\mathcal B} = -\frac{1}{|\mathcal B|} \sum_{t\in\mathcal B} \sum_{b\in\mathcal A} \pi_{\omega,\boldsymbol{\theta}}(b| s_t) \log\pi_{\omega,\boldsymbol{\theta}}(b| s_t).
    $$

11. Update $(\omega,\boldsymbol{\theta},\phi)$ by descending $\mathcal L_{\mathrm{actor}}+c_v\mathcal L_V-c_{\mathrm{ent}}\mathcal H_{\mathcal B}$.

12. **end for**

13. Set $(\omega_{k+1},\boldsymbol{\theta}_{k+1},\phi_{k+1}) \gets(\omega,\boldsymbol{\theta},\phi)$.

14. **end for**

**Table 4.** Shared experimental settings for All algorithms in Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Total environment steps | $30{,}000{,}000$ | $25{,}000{,}000$ |
| Number of parallel environments | 8 | 32 |
| Rollout length per environment | 128 | 256 |
| Samples collected per rollout | 1,024 | 8,192 |
| Discount factor $\gamma$ | 0.99 | 0.999 |
| GAE parameter $\lambda$ | 0.95 | 0.95 |
| Frame stack | 4 | 4 |
| Training levels | n/a | 100 |
| Evaluation levels | n/a | 100 |

**Table 5.** LOCAL hyperparameters for Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Batch size | 256 | 256 |
| Update epochs | 1 | 1 |
| Learning rate | $2.5\times10^{-4}$ | $2.5\times10^{-4}$ |
| Entropy coefficient | 0.01 | 0.01 |
| Value-loss coefficient | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 |
| Optimizer | Adam | Adam |
| Target-logit scale $\eta$ | 1.0 | 1.0 |

**Table 6.** PPO hyperparameters for Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Batch size | 256 | 256 |
| PPO epochs | 4 | 3 |
| Learning rate | $2.5\times10^{-4}$ | $5\times10^{-4}$ |
| Entropy coefficient | 0.01 | 0.01 |
| Value-loss coefficient | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 |
| Optimizer | Adam | Adam |
| Clipping range | 0.1 | 0.2 |

**Table 7.** ACKTR hyperparameters for Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Batch size | 1024 | 1024 |
| Actor learning rate | $7\times10^{-4}$ | $1\times10^{-3}$ |
| Entropy coefficient | 0.01 | 0.01 |
| Value-loss coefficient | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 |
| Optimizer | K-FAC | K-FAC |
| K-FAC momentum | 0.9 | 0.9 |
| K-FAC damping | 0.003 | 0.01 |
| K-FAC exponential moving average | 0.95 | 0.95 |
| Covariance update frequency | 1 | 1 |
| Inverse update frequency | 20 | 20 |

**Table 8.** V-MPO hyperparameters for Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Batch size | 256 | 1024 |
| V-MPO update epochs | 4 | 4 |
| Learning rate | $1\times10^{-4}$ | $1\times 10^{-4}$ |
| Entropy coefficient | 0 | 0 |
| Value-loss coefficient | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 |
| Optimizer | Adam | Adam |
| Top-$k$ fraction | 0.5 | 0.5 |
| KL constraint for temperature $\epsilon_{\eta}$ | 0.01 | 0.02 |
| KL constraint for policy update $\epsilon_{\alpha}$ | 0.002 | 0.01 |
| Initial temperature $\eta$ | 0.5 | 1.0 |
| Initial KL multiplier $\alpha$ | 0.5 | 5.0 |
| Dual learning rate | $3\times10^{-5}$ | $3\times10^{-5}$ |
| Target-network update interval | 10 | 1 |

**Table 9.** MDPO hyperparameters for Atari and Procgen.

| Hyperparameter | Atari | Procgen |
|:---|:---|:---|
| Batch size | 256 | 1024 |
| update epochs | 4 | 4 |
| Learning rate | $1\times10^{-4}$ | $1\times10^{-4}$ |
| Entropy coefficient | 0.0 | 0.0 |
| Value-loss coefficient | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 |
| Optimizer | Adam | Adam |

### B.3 Implementation for LLM post-training

Our LLM experiments use the `verl` framework, the open-source implementation of HybridFlow (Sheng et al. 2024), and implement LOCAL within its established and empirically stable on-policy post-training pipelines rather than attempting to reproduce idealized condition of the theory. In each paired comparison, we retain the standard rollout, advantage-estimation, and minibatch-optimization designs of PPO with GAE for RLHF and of PPO with GAE or GRPO with group-relative advantages for RLVR, replacing only the actor objective (Schulman et al. 2017; Shao et al. 2024).

**Algorithm 2.** Top-$K$ LOCAL

**Require:** Initial actor parameters $\boldsymbol{\theta}$; optional critic parameters $\phi$; Top-$K$ size $K$; step size $\eta$.

1. **for** iteration $k = 0,1,2,\ldots$ **do**

2. Rollout $\pi_k$ to collect trajectories $\{(s_i,a_i,r_i,s'_i,\log\pi_k(a_i| s_i))\}_{i=1}^N.$

3. Estimate advantages $\{\widehat A_i\}$. ▷ Use GRPO or GAE

4. **if** a critic is used **then**

5. Estimate value targets $\{\widehat R_i\}$.

6. **end if**

7. For each sampled state-action pair $(s_i,a_i)$, store the old-policy Top-$K$ support:

   $$
   \mathcal T_i^K = \operatorname{TopK}\!\left(\boldsymbol{\pi}_k^{s_i}, K\right).
   $$

8. **for** each actor minibatch $\mathcal B$ **do**

9. Compute the Top-$K$ approximated logit residual

   $$
   \delta_t^K = z_{\boldsymbol{\theta}}^{s_t}(a_t) - z_{\boldsymbol{\theta}_k}^{s_t}(a_t) - \sum_{b\in\mathcal T_t^K} \frac{ \pi_k(b| s_t) }{ \sum_{j\in\mathcal T_t^K} \pi_k(j| s_t) } \left[ z_{\boldsymbol{\theta}}^{s_t}(b) - z_{\boldsymbol{\theta}_k}^{s_t}(b) \right] - \eta\widehat A_t.
   $$

10. Compute the actor loss:

    $$
    \mathcal L_\pi = \frac{1}{2|\mathcal B|} \sum_{t\in\mathcal B} \left( \delta_t^K \right)^2.
    $$

11. Update actor parameters $\boldsymbol{\theta}$ by descending $\mathcal L_\pi$.

12. **end for**

13. **if** a critic is used **then**

14. Update critic parameters $\phi.$

15. **end if**

16. **end for**

**Experiment setup for RLVR.** For the RLVR experiments, we use four instruction-tuned models: Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct (Yang, Yang, et al. 2024), as well as Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct (Team 2024). We evaluate the post-trained models on MATH-500 (Lightman et al. 2024), a hard subset of MATH (Hendrycks et al. 2021), GSM8K (Cobbe et al. 2021), GSM-P1 and GSM-P2 (Mirzadeh et al. 2025), GPQA (Rein et al. 2023), AMC 2023 (Yang, Zhang, et al. 2024), MMLU-Pro (Wang et al. 2024), and HotpotQA (Yang et al. 2018).

**Hyperparameter selection.** We select hyperparameters on Llama-3.2-3B and use them unchanged for the other models. This is done separately for RLVR with GRPO advantages, RLVR with PPO advantages, and RLHF. In each case, the baseline keeps the standard clip range of $0.2$ and its actor learning rate is chosen from $\{10^{-5}, 10^{-6}\}$. LOCAL uses the learning rate selected for the baseline and searches only $\eta \in \{1, 5, 10\}$, which gives two configurations for the baseline and three for LOCAL. The selected step size is $\eta = 5$ with GRPO advantages and $\eta = 1$ with PPO advantages and in RLHF (Table 10). For RLVR, configurations are compared by validation accuracy on the fixed 10% subset of MATH-500 and for RLHF by the training reward. For every run we report the checkpoint at the end of training, without any checkpoint selection.

**Hardware.** All RLHF and RLVR experiments use NVIDIA H200 GPUs. Each run uses one GPU for Qwen2.5-3B-Instruct and Llama-3.2-3B-Instruct, two GPUs for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.

**Table 10.** Large language model post-training configurations for RLHF and RLVR.

| Configuration | RLHF | RLVR |
|:---|:---|:---|
| Training data | `full_hh_rlhf` (Bai et al. 2022) | 6,000 MATH (Hendrycks et al. 2021) $+$ 1,500 GSM8K (Cobbe et al. 2021) |
| Reward model | `Skywork/Skywork-Reward-V2-Llama-3.2-3B` | - |
| Maximum prompt length | 128 | 2,048 |
| Maximum response length | 128 | 2,048 |
| Global prompt batch size | 32 | 64 |
| Prompt minibatch size | 8 | 16 |
| PPO epochs | 1 | 1 |
| Optimizer | AdamW ($\beta_1=0.9,\beta_2=0.999$) | AdamW ($\beta_1=0.9,\beta_2=0.999$) |
| Actor learning rate | $1\times10^{-6}$ | $1\times10^{-6}$ |
| Critic learning rate | $1\times10^{-5}$ | $1\times10^{-5}$ (PPO Adv.) |
| Weight decay | 0 | 0 |
| Discount factor $\gamma$ | 1.0 | 1.0 |
| GAE parameter $\lambda$ | 1.0 | 1.0 (PPO Adv.) |
| Random seed | 42 | 41, 42, 43 |
| Loss aggregation | `token-mean` | `token-mean` |
| Temperature | 1.0 | 1.0 |
| top-$p$ | 1.0 | 1.0 |
| top-$k$ | -1 | -1 |
| Group Size | 1 | 8 (GRPO Adv.) / 1 (PPO Adv.) |
| Actor KL loss coefficient | 0.0 | 0.0 |
| PPO clip range (PPO / GRPO) | 0.2 | 0.2 |
| LOCAL $\eta$ | 1.0 | 5.0 (GRPO Adv.) / 1.0 (PPO Adv.) |
| LOCAL $K$ | 64 | 64 |

**Answer extraction.** The original scorer for GPQA (Rein et al. 2023), MMLU-Pro (Wang et al. 2024), and HotpotQA (Yang et al. 2018) accepts an answer only in the required output format, so a response that gives the answer in another format is scored as incorrect. The permissive scorer also extracts answers given in other formats, and leaves the mathematical benchmarks unchanged. The General Avg. in Table 2 uses the permissive scorer and counts HotpotQA once, as the mean of EM and F1. Table 20 reports the per-task scores with the permissive scorer, and Table 11 reports the same runs with the original scorer.

**Table 11.** Per-task general capabilities of the RLVR runs with the original answer extraction. Avg. (3 tasks) is the General Avg. which counts HotpotQA once as the mean of EM and F1, and Avg. (4 scores) is the mean of the four columns. Entries follow Table 2.

| Model | Adv. | Method | GPQA | MMLU Pro | HotpotQA EM | HotpotQA F1 | Avg. (3 tasks) | Avg. (4 scores) |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Llama-3.2-3B | Base | Base | 17.38 | 25.21 | 20.26 | 28.01 | 22.24 | 22.72 |
| Llama-3.2-3B | PPO | PPO | 22.53$_{\pm 4.16}$ | **28.77**$_{\pm 2.46}$ | 11.14$_{\pm 8.11}$ | 14.75$_{\pm 10.70}$ | 21.41$_{\pm 4.28}$ | 19.29$_{\pm 5.54}$ |
| Llama-3.2-3B | PPO | LOCAL | **23.02**$_{\pm 3.31}$ | 28.15$_{\pm 1.69}$ | **18.91**$_{\pm 2.56}$ | **25.02**$_{\pm 3.59}$ | **24.38**$_{\pm 0.63}$ | **23.78**$_{\pm 0.32}$ |
| Llama-3.2-3B | GRPO | GRPO | 15.24$_{\pm 5.30}$ | 31.45$_{\pm 3.45}$ | 13.61$_{\pm 7.05}$ | 18.43$_{\pm 9.11}$ | 20.91$_{\pm 5.19}$ | 19.69$_{\pm 5.87}$ |
| Llama-3.2-3B | GRPO | LOCAL | **16.61**$_{\pm 7.08}$ | **31.87**$_{\pm 1.06}$ | **21.57**$_{\pm 6.48}$ | **29.49**$_{\pm 9.87}$ | **24.67**$_{\pm 3.26}$ | **24.88**$_{\pm 4.16}$ |
| Llama-3.1-8B | Base | Base | 24.83 | 34.46 | 45.34 | 58.60 | 37.09 | 40.81 |
| Llama-3.1-8B | PPO | PPO | 26.13$_{\pm 0.21}$ | **37.01**$_{\pm 0.29}$ | 45.45$_{\pm 0.28}$ | 58.73$_{\pm 0.36}$ | 38.41$_{\pm 0.26}$ | 41.83$_{\pm 0.27}$ |
| Llama-3.1-8B | PPO | LOCAL | **26.41**$_{\pm 0.59}$ | 36.72$_{\pm 0.05}$ | **45.98**$_{\pm 0.24}$ | **59.44**$_{\pm 0.33}$ | **38.61**$_{\pm 0.23}$ | **42.14**$_{\pm 0.23}$ |
| Llama-3.1-8B | GRPO | GRPO | **26.24**$_{\pm 0.31}$ | 38.35$_{\pm 0.25}$ | 46.15$_{\pm 0.15}$ | 59.66$_{\pm 0.25}$ | 39.16$_{\pm 0.16}$ | 42.60$_{\pm 0.12}$ |
| Llama-3.1-8B | GRPO | LOCAL | 26.09$_{\pm 0.54}$ | **38.57**$_{\pm 0.12}$ | **46.32**$_{\pm 0.28}$ | **59.93**$_{\pm 0.39}$ | **39.26**$_{\pm 0.22}$ | **42.73**$_{\pm 0.24}$ |
| Qwen2.5-3B | Base | Base | 27.82 | 37.62 | 27.36 | 34.27 | 32.09 | 31.77 |
| Qwen2.5-3B | PPO | PPO | 29.00$_{\pm 0.27}$ | **37.88**$_{\pm 0.04}$ | 26.50$_{\pm 1.33}$ | 33.25$_{\pm 1.76}$ | 32.25$_{\pm 0.41}$ | 31.66$_{\pm 0.69}$ |
| Qwen2.5-3B | PPO | LOCAL | **29.48**$_{\pm 0.60}$ | 37.87$_{\pm 0.08}$ | **27.21**$_{\pm 0.44}$ | **34.17**$_{\pm 0.58}$ | **32.68**$_{\pm 0.32}$ | **32.18**$_{\pm 0.35}$ |
| Qwen2.5-3B | GRPO | GRPO | 29.12$_{\pm 0.57}$ | 39.98$_{\pm 0.81}$ | 19.16$_{\pm 7.97}$ | 23.66$_{\pm 9.99}$ | 30.17$_{\pm 2.91}$ | 27.98$_{\pm 4.43}$ |
| Qwen2.5-3B | GRPO | LOCAL | **29.56**$_{\pm 0.20}$ | **40.43**$_{\pm 0.64}$ | **37.54**$_{\pm 6.68}$ | **47.58**$_{\pm 8.72}$ | **37.51**$_{\pm 2.52}$ | **38.78**$_{\pm 3.81}$ |
| Qwen2.5-7B | Base | Base | 32.73 | 41.50 | 49.04 | 62.42 | 43.32 | 46.42 |
| Qwen2.5-7B | PPO | PPO | 32.87$_{\pm 0.85}$ | 41.57$_{\pm 0.44}$ | **49.16**$_{\pm 0.07}$ | **62.53**$_{\pm 0.06}$ | 43.43$_{\pm 0.37}$ | 46.53$_{\pm 0.28}$ |
| Qwen2.5-7B | PPO | LOCAL | **33.37**$_{\pm 0.94}$ | **41.81**$_{\pm 0.24}$ | 49.09$_{\pm 0.06}$ | 62.46$_{\pm 0.06}$ | **43.65**$_{\pm 0.39}$ | **46.68**$_{\pm 0.30}$ |
| Qwen2.5-7B | GRPO | GRPO | **33.00**$_{\pm 0.15}$ | 41.12$_{\pm 0.12}$ | **49.19**$_{\pm 0.04}$ | **62.56**$_{\pm 0.06}$ | **43.33**$_{\pm 0.04}$ | **46.47**$_{\pm 0.04}$ |
| Qwen2.5-7B | GRPO | LOCAL | 32.03$_{\pm 0.76}$ | **41.78**$_{\pm 0.02}$ | 49.15$_{\pm 0.05}$ | 62.53$_{\pm 0.04}$ | 43.22$_{\pm 0.27}$ | 46.37$_{\pm 0.21}$ |

Table 12 reports how often each extractor finds no answer.

**Table 12.** Share of responses (%) in which the answer extractor finds no answer, for the original and the permissive extractor, averaged over three training seeds (Base is evaluated once). Such responses are scored as incorrect under both extractors.

| Model | Adv. | Method | GPQA Original | GPQA Permissive | MMLU-Pro Original | MMLU-Pro Permissive | HotpotQA Original | HotpotQA Permissive |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Llama-3.2-3B | Base | Base | 41.3 | 30.7 | 28.1 | 18.5 | 45.7 | 2.3 |
| Llama-3.2-3B | PPO | PPO | 23.7 | 8.6 | 22.1 | 6.4 | 72.2 | 1.9 |
| Llama-3.2-3B | PPO | LOCAL | 23.6 | 6.6 | 19.2 | 6.9 | 55.3 | 1.7 |
| Llama-3.2-3B | GRPO | GRPO | 48.4 | 7.2 | 16.7 | 4.5 | 62.2 | 7.1 |
| Llama-3.2-3B | GRPO | LOCAL | 44.9 | 10.9 | 19.1 | 9.7 | 45.8 | 5.9 |
| Llama-3.1-8B | Base | Base | 19.8 | 13.5 | 21.7 | 16.7 | 10.6 | 0.8 |
| Llama-3.1-8B | PPO | PPO | 16.5 | 9.1 | 17.9 | 13.2 | 10.3 | 0.7 |
| Llama-3.1-8B | PPO | LOCAL | 16.7 | 9.4 | 18.1 | 13.3 | 9.3 | 0.6 |
| Llama-3.1-8B | GRPO | GRPO | 17.4 | 9.1 | 16.9 | 11.9 | 9.0 | 0.5 |
| Llama-3.1-8B | GRPO | LOCAL | 17.2 | 8.9 | 16.0 | 11.3 | 8.8 | 0.5 |
| Qwen2.5-3B | Base | Base | 0.4 | 0.4 | 5.9 | 3.8 | 42.0 | 0.6 |
| Qwen2.5-3B | PPO | PPO | 0.5 | 0.5 | 6.2 | 4.3 | 43.0 | 0.5 |
| Qwen2.5-3B | PPO | LOCAL | 0.4 | 0.4 | 6.0 | 4.0 | 41.5 | 0.5 |
| Qwen2.5-3B | GRPO | GRPO | 2.2 | 1.3 | 8.5 | 7.4 | 60.1 | 0.6 |
| Qwen2.5-3B | GRPO | LOCAL | 1.6 | 1.0 | 7.0 | 5.2 | 25.3 | 2.0 |
| Qwen2.5-7B | Base | Base | 1.4 | 0.4 | 2.5 | 0.3 | 1.0 | 0.6 |
| Qwen2.5-7B | PPO | PPO | 2.5 | 0.8 | 1.9 | 0.3 | 1.2 | 0.7 |
| Qwen2.5-7B | PPO | LOCAL | 1.9 | 0.5 | 1.9 | 0.3 | 1.0 | 0.7 |
| Qwen2.5-7B | GRPO | GRPO | 3.5 | 1.0 | 2.4 | 0.3 | 1.2 | 0.7 |
| Qwen2.5-7B | GRPO | LOCAL | 3.8 | 1.0 | 2.2 | 0.3 | 1.2 | 0.7 |

**Computational cost.** Tables 13 and 14 report the computational cost of the RLVR runs in Table 2 (seed $42$) with PPO and GRPO advantages, respectively, with each pair of methods trained on the same hardware. Relative to the corresponding baseline, LOCAL increases the total wall-clock time by $1.4\%$–$8.3\%$ and the average per-step training time by $3.0\%$–$9.6\%$, and reduces the training throughput by $2.0\%$–$9.9\%$.

**Table 13.** Training efficiency with PPO advantages. Llama-3.2-3B and Qwen2.5-3B are trained on a single NVIDIA H200 GPU, and Llama-3.1-8B and Qwen2.5-7B on two NVIDIA H200 GPUs.

| Model | Method | Total Time (h) | Step Time (s) | Throughput (tokens/s/GPU) |
|:---|:---|:---|:---|:---|
| Llama-3.2-3B | PPO | 9.59 | 22.47 | 1,548 |
| Llama-3.2-3B | LOCAL | 9.82 | 24.62 | 1,442 |
| Llama-3.1-8B | PPO | 6.41 | 35.78 | 587 |
| Llama-3.1-8B | LOCAL | 6.71 | 38.15 | 560 |
| Qwen2.5-3B | PPO | 4.39 | 27.58 | 1,634 |
| Qwen2.5-3B | LOCAL | 4.45 | 29.36 | 1,541 |
| Qwen2.5-7B | PPO | 4.70 | 30.36 | 735 |
| Qwen2.5-7B | LOCAL | 4.84 | 31.27 | 720 |

**Table 14.** Training efficiency with GRPO advantages. Llama-3.2-3B and Qwen2.5-3B are trained on a single NVIDIA H200 GPU, and Llama-3.1-8B and Qwen2.5-7B on two NVIDIA H200 GPUs.

| Model | Method | Total Time (h) | Step Time (s) | Throughput (tokens/s/GPU) |
|:---|:---|:---|:---|:---|
| Llama-3.2-3B | GRPO | 12.27 | 66.36 | 4,756 |
| Llama-3.2-3B | LOCAL | 12.82 | 72.75 | 4,286 |
| Llama-3.1-8B | GRPO | 11.23 | 72.83 | 2,257 |
| Llama-3.1-8B | LOCAL | 11.83 | 78.48 | 2,087 |
| Qwen2.5-3B | GRPO | 10.31 | 75.45 | 4,603 |
| Qwen2.5-3B | LOCAL | 11.17 | 82.37 | 4,364 |
| Qwen2.5-7B | GRPO | 10.33 | 75.24 | 2,351 |
| Qwen2.5-7B | LOCAL | 11.13 | 81.31 | 2,187 |

## C Additional Results

### C.1 Atari Games

Figure 4 and Figure 5 presents the evaluation reward throughout training for 57 Atari environments. The solid curves show the mean performance over 5 random seeds, while the shaded regions indicate the standard deviation across seeds. Table 15 presents HNS for each environment, sorted by LOCAL.

> **Figure 4.** Evaluation reward vs. Environment steps of 57 Atari games (Part 1).

> **Figure 5.** Evaluation reward vs. Environment steps of 57 Atari games (Part 2).

**Table 15.** Per-environment human-normalized scores (Human score: 100), sorted by LOCAL. Each entry reports the mean, with the sample standard deviation across distinct seeds shown as a superscript.

| Environment | LOCAL | PPO | ACKTR | V-MPO | MDPO |
|:---|:---|:---|:---|:---|:---|
| VideoPinball | **19560.80**$^{\pm 8594.37}$ | $645.07^{\pm 766.07}$ | $1169.67^{\pm 367.95}$ | $942.02^{\pm 468.19}$ | $2202.94^{\pm 1003.00}$ |
| DemonAttack | **5736.70**$^{\pm 184.43}$ | $1058.23^{\pm 398.99}$ | $2167.81^{\pm 648.73}$ | $45.91^{\pm 27.12}$ | $4648.66^{\pm 478.21}$ |
| Atlantis | $5485.91^{\pm 322.58}$ | $5219.97^{\pm 316.59}$ | $5783.59^{\pm 230.87}$ | $5529.59^{\pm 321.74}$ | **5979.30**$^{\pm 34.55}$ |
| Breakout | **1857.29**$^{\pm 426.46}$ | $1112.04^{\pm 189.58}$ | $365.71^{\pm 118.88}$ | $227.00^{\pm 96.68}$ | $803.94^{\pm 168.08}$ |
| Assault | **1606.22**$^{\pm 846.55}$ | $695.26^{\pm 166.97}$ | $826.06^{\pm 672.19}$ | $228.23^{\pm 56.82}$ | $289.15^{\pm 25.06}$ |
| UpNDown | $1591.72^{\pm 1357.00}$ | **1913.65**$^{\pm 431.62}$ | $811.43^{\pm 1100.71}$ | $1275.78^{\pm 443.77}$ | $774.75^{\pm 1094.18}$ |
| Phoenix | **1047.34**$^{\pm 361.46}$ | $352.55^{\pm 40.29}$ | $175.76^{\pm 27.38}$ | $71.85^{\pm 31.84}$ | $426.58^{\pm 313.73}$ |
| Boxing | **817.50**$^{\pm 8.74}$ | $778.61^{\pm 18.57}$ | $367.00^{\pm 411.90}$ | $767.33^{\pm 63.89}$ | $816.11^{\pm 16.67}$ |
| Gopher | **810.52**$^{\pm 1251.24}$ | $33.21^{\pm 5.33}$ | $29.90^{\pm 5.56}$ | $28.44^{\pm 21.52}$ | $86.49^{\pm 85.19}$ |
| StarGunner | **765.76**$^{\pm 66.08}$ | $558.72^{\pm 43.54}$ | $435.18^{\pm 62.59}$ | $73.35^{\pm 20.71}$ | $565.54^{\pm 19.79}$ |
| DoubleDunk | $746.97^{\pm 62.47}$ | $648.48^{\pm 145.33}$ | $769.70^{\pm 17.50}$ | $769.70^{\pm 17.50}$ | **812.12**$^{\pm 10.50}$ |
| Defender | **739.18**$^{\pm 802.27}$ | $310.03^{\pm 40.64}$ | $170.82^{\pm 148.90}$ | $119.46^{\pm 126.62}$ | $465.84^{\pm 300.19}$ |
| Krull | $647.04^{\pm 55.49}$ | $819.19^{\pm 54.43}$ | **889.64**$^{\pm 31.04}$ | $619.40^{\pm 54.56}$ | $650.52^{\pm 131.99}$ |
| CrazyClimber | $447.70^{\pm 75.87}$ | $416.26^{\pm 48.05}$ | $257.37^{\pm 195.48}$ | $273.98^{\pm 188.19}$ | **498.01**$^{\pm 31.37}$ |
| RoadRunner | $446.55^{\pm 10.70}$ | **570.52**$^{\pm 21.80}$ | $254.04^{\pm 80.32}$ | $336.99^{\pm 84.52}$ | $290.10^{\pm 138.01}$ |
| TimePilot | $355.29^{\pm 119.01}$ | $101.37^{\pm 67.00}$ | $94.63^{\pm 43.13}$ | $264.51^{\pm 216.84}$ | **503.97**$^{\pm 172.10}$ |
| Jamesbond | $285.24^{\pm 109.45}$ | $281.96^{\pm 46.83}$ | $399.93^{\pm 143.54}$ | $144.27^{\pm 58.51}$ | **2144.87**$^{\pm 2482.48}$ |
| Kangaroo | $251.63^{\pm 144.78}$ | **373.16**$^{\pm 107.55}$ | $88.90^{\pm 36.83}$ | $47.94^{\pm 9.87}$ | $89.44^{\pm 90.52}$ |
| FishingDerby | **237.26**$^{\pm 8.59}$ | $205.66^{\pm 6.96}$ | $149.43^{\pm 40.93}$ | $-9.62^{\pm 4.79}$ | $220.57^{\pm 0.38}$ |
| Robotank | $229.04^{\pm 24.68}$ | $120.79^{\pm 61.18}$ | $213.57^{\pm 78.98}$ | $107.04^{\pm 12.97}$ | **247.42**$^{\pm 110.35}$ |
| Asterix | **215.72**$^{\pm 53.27}$ | $56.42^{\pm 6.91}$ | $38.01^{\pm 20.26}$ | $41.21^{\pm 10.50}$ | $93.13^{\pm 41.46}$ |
| YarsRevenge | **184.29**$^{\pm 14.31}$ | $167.47^{\pm 17.54}$ | $110.79^{\pm 10.61}$ | $49.75^{\pm 16.14}$ | $179.32^{\pm 17.37}$ |
| Enduro | **178.19**$^{\pm 21.07}$ | $90.75^{\pm 16.99}$ | $42.53^{\pm 49.04}$ | $3.39^{\pm 4.85}$ | $114.06^{\pm 48.55}$ |
| BankHeist | **158.94**$^{\pm 6.34}$ | $103.40^{\pm 68.57}$ | $80.06^{\pm 62.44}$ | $2.19^{\pm 2.31}$ | $74.59^{\pm 74.93}$ |
| Tutankham | **158.57**$^{\pm 23.77}$ | $106.50^{\pm 49.26}$ | $121.17^{\pm 14.87}$ | $68.35^{\pm 12.16}$ | $46.22^{\pm 46.81}$ |
| Qbert | **146.58**$^{\pm 21.35}$ | $136.08^{\pm 10.50}$ | $116.19^{\pm 28.73}$ | $27.67^{\pm 6.88}$ | $31.75^{\pm 2.45}$ |
| WizardOfWor | $144.44^{\pm 44.44}$ | $140.27^{\pm 38.61}$ | $79.16^{\pm 26.14}$ | $86.19^{\pm 51.22}$ | **192.14**$^{\pm 14.92}$ |
| SpaceInvaders | **142.74**$^{\pm 12.05}$ | $55.75^{\pm 8.41}$ | $41.58^{\pm 6.66}$ | $30.65^{\pm 8.41}$ | $38.58^{\pm 20.68}$ |
| KungFuMaster | $141.53^{\pm 18.95}$ | $118.27^{\pm 18.30}$ | $85.53^{\pm 37.41}$ | $100.89^{\pm 32.26}$ | **195.03**$^{\pm 22.46}$ |
| Zaxxon | **138.58**$^{\pm 9.28}$ | $123.27^{\pm 34.89}$ | $86.48^{\pm 32.30}$ | $-0.36^{\pm 0.00}$ | $10.80^{\pm 18.39}$ |
| Pong | **117.73**$^{\pm 0.34}$ | $114.31^{\pm 3.21}$ | $101.31^{\pm 26.49}$ | $106.73^{\pm 10.42}$ | $106.14^{\pm 18.32}$ |
| Hero | **115.80**$^{\pm 5.09}$ | $110.77^{\pm 6.44}$ | $77.14^{\pm 44.20}$ | $8.15^{\pm 9.86}$ | $20.40^{\pm 11.51}$ |
| ChopperCommand | **107.79**$^{\pm 38.73}$ | $48.18^{\pm 11.07}$ | $40.94^{\pm 11.92}$ | $77.80^{\pm 41.96}$ | $66.94^{\pm 28.68}$ |
| Freeway | $90.14^{\pm 50.39}$ | $72.30^{\pm 1.76}$ | $54.73^{\pm 36.52}$ | $57.09^{\pm 31.93}$ | **109.68**$^{\pm 1.86}$ |
| Riverraid | **79.23**$^{\pm 18.53}$ | $53.97^{\pm 10.12}$ | $10.42^{\pm 1.54}$ | $16.55^{\pm 13.70}$ | $31.80^{\pm 17.27}$ |
| Tennis | $77.55^{\pm 71.78}$ | $93.03^{\pm 50.30}$ | $35.48^{\pm 35.71}$ | $117.42^{\pm 66.36}$ | **147.10**$^{\pm 0.00}$ |
| BattleZone | $71.04^{\pm 14.37}$ | $65.72^{\pm 17.44}$ | $49.14^{\pm 7.52}$ | $34.50^{\pm 31.36}$ | **91.13**$^{\pm 4.51}$ |
| Berzerk | **59.16**$^{\pm 14.28}$ | $45.09^{\pm 10.41}$ | $25.92^{\pm 13.32}$ | $21.81^{\pm 3.96}$ | $51.86^{\pm 33.40}$ |
| Amidar | **58.40**$^{\pm 8.83}$ | $36.38^{\pm 16.20}$ | $8.84^{\pm 3.54}$ | $7.92^{\pm 3.33}$ | $5.51^{\pm 3.22}$ |
| IceHockey | $54.96^{\pm 4.08}$ | $60.12^{\pm 2.81}$ | $58.26^{\pm 6.56}$ | $50.21^{\pm 30.14}$ | **71.07**$^{\pm 0.83}$ |
| NameThisGame | $54.48^{\pm 9.80}$ | $55.47^{\pm 6.43}$ | **118.97**$^{\pm 16.62}$ | $33.84^{\pm 21.95}$ | $52.61^{\pm 4.91}$ |
| Surround | **47.03**$^{\pm 22.77}$ | $40.85^{\pm 14.86}$ | $25.21^{\pm 28.59}$ | $25.58^{\pm 18.85}$ | $24.44^{\pm 22.48}$ |
| MsPacman | **42.49**$^{\pm 14.93}$ | $35.48^{\pm 7.75}$ | $18.71^{\pm 12.25}$ | $28.39^{\pm 8.24}$ | $28.57^{\pm 2.33}$ |
| BeamRider | $33.58^{\pm 9.79}$ | $22.84^{\pm 8.74}$ | $9.63^{\pm 17.84}$ | $8.61^{\pm 5.08}$ | **33.70**$^{\pm 6.32}$ |
| Centipede | **33.19**$^{\pm 7.88}$ | $26.52^{\pm 10.96}$ | $12.05^{\pm 7.35}$ | $-6.93^{\pm 9.89}$ | $17.07^{\pm 10.40}$ |
| Alien | **24.93**$^{\pm 4.45}$ | $14.45^{\pm 3.27}$ | $-3.30^{\pm \text{0.00}}$ | $13.93^{\pm 7.30}$ | $18.19^{\pm 5.24}$ |
| Gravitar | $15.32^{\pm 2.39}$ | **50.14**$^{\pm 19.74}$ | $4.07^{\pm 1.27}$ | $20.59^{\pm 10.22}$ | $24.97^{\pm 7.16}$ |
| Bowling | $13.24^{\pm 2.80}$ | $30.56^{\pm 2.10}$ | $7.09^{\pm 0.87}$ | **33.98**$^{\pm 8.81}$ | $5.16^{\pm 0.25}$ |
| Solaris | **10.21**$^{\pm 3.48}$ | $3.49^{\pm 4.00}$ | $4.72^{\pm 5.80}$ | $-2.73^{\pm 5.98}$ | $3.88^{\pm 8.73}$ |
| Asteroids | $5.22^{\pm 0.81}$ | $1.48^{\pm 0.61}$ | $2.70^{\pm 0.31}$ | $1.14^{\pm 0.44}$ | **5.89**$^{\pm 4.12}$ |
| Frostbite | $5.21^{\pm 0.55}$ | **57.29**$^{\pm 103.48}$ | $24.01^{\pm 37.24}$ | $12.98^{\pm 16.37}$ | $4.70^{\pm 0.57}$ |
| Pitfall | **3.43**$^{\pm 0.00}$ | $3.00^{\pm 0.85}$ | $3.18^{\pm 0.50}$ | **3.43**$^{\pm 0.00}$ | **3.43**$^{\pm 0.00}$ |
| Seaquest | **3.36**$^{\pm 1.16}$ | $2.01^{\pm 0.04}$ | $2.62^{\pm 1.00}$ | $1.98^{\pm 0.07}$ | $2.08^{\pm 0.06}$ |
| PrivateEye | **0.27**$^{\pm 0.34}$ | $0.10^{\pm 0.01}$ | $-0.01^{\pm 0.05}$ | $0.00^{\pm 0.07}$ | $0.06^{\pm 0.08}$ |
| MontezumaRevenge | **0.00**$^{\pm 0.00}$ | **0.00**$^{\pm 0.00}$ | **0.00**$^{\pm 0.00}$ | **0.00**$^{\pm 0.00}$ | **0.00**$^{\pm 0.00}$ |
| Venture | $0.00^{\pm 0.00}$ | **2.81**$^{\pm 5.61}$ | $0.00^{\pm 0.00}$ | $0.00^{\pm 0.00}$ | $0.00^{\pm 0.00}$ |
| Skiing | $-59.99^{\pm 82.23}$ | **22.78**$^{\pm 30.04}$ | $3.79^{\pm 5.99}$ | $-18.87^{\pm 94.95}$ | $-101.10^{\pm 0.00}$ |

**Table 16.** Aggregate Atari human-normalized scores (Human score: 100) over $55$ environments, excluding VideoPinball and Gopher.

| Algorithm | Atari HNS (55 environments) IQM ($\pm$ bootstrap SE) | Atari HNS (55 environments) Mean ($\pm$ seed SD) | Atari HNS (55 environments) Median ($\pm$ bootstrap SE) |
|:---|:---|:---|:---|
| LOCAL | **137.15**$^{\pm 4.00}$ | **472.14**$^{\pm 18.74}$ | **138.58**$^{\pm 6.81}$ |
| V-MPO | $45.15^{\pm 2.07}$ | $217.40^{\pm 11.32}$ | $34.50^{\pm 3.64}$ |
| ACKTR | $73.56^{\pm 3.65}$ | $285.78^{\pm 15.10}$ | $77.14^{\pm 7.24}$ |
| PPO | $104.19^{\pm 2.67}$ | $321.89^{\pm 19.86}$ | $93.03^{\pm 9.33}$ |
| MDPO | $102.76^{\pm 4.64}$ | $400.51^{\pm 67.63}$ | $74.59^{\pm 7.07}$ |

### C.2 Procgen

Figure 6 presents the evaluation reward throughout training for all evaluated Procgen environments. Each agent is trained on a fixed set of $100$ levels and evaluated on the same $100$ levels, so the curves report sample efficiency of methods. The solid curves show the mean performance over 5 random seeds, while the shaded regions indicate the standard deviation across seeds.

> **Figure 6.** Evaluation reward on 100 levels vs. environment steps for all $16$ Procgen games.

### C.3 Additional Results for SDO ablation on Atari Games

We examine how the choice of SDO affects finite-sample target fitting in Atari. For both advantage and $Q$-value targets, we compare zero offset, uniform centering, and the optimized SDO $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$. At the policy-space level, these SDOs represent the same exact state-wise softmax update. Under shared nonlinear function approximation, however, they define different fitting targets and can lead to different optimization behavior.

> **Figure 7.** **SDO ablation with advantage-based targets on Atari.** Rows correspond to Breakout, Qbert, and Seaquest. Columns report evaluation reward, gradient norm and fitting loss on logarithmic scales, policy entropy, and KL divergence during training. In the KL column, triangular markers denote values clipped at the displayed upper limit, while the grayscale strips report the rate of $+\infty$ KL values; darker cells indicate higher rates, and the percentages on the right summarize the corresponding rates. The optimal SDO $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$ produces more stable gradients and losses, avoids entropy collapse, and achieves the highest evaluation reward in all three environments.

**Advantage-based targets.** As shown in Figure 7, in Breakout and Qbert, zero offset and uniform centering are associated with rapidly increasing gradient norms and losses, early entropy collapse, and little reward improvement. In Seaquest, the three variants initially improve at similar rates, but the zero offset and uniform centering regress after their entropy decreases, whereas $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$ retains nonzero entropy and continues improving. Moreover, the reported $+\infty$ KL rate is zero for $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$ in all three environments, compared with rates between $49.6\%$ and $63.2\%$ for zero offset and uniform centering.

> **Figure 8.** **SDO ablation with $Q$-value targets on Atari.** Rows correspond to Breakout, Qbert, and Seaquest, and the columns follow Figure 7. The $Q$-value target with zero offset is exactly the negative-entropy instance of AMPO. Compared with zero offset and uniform centering, the optimal SDO $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$ consistently produces smaller gradient norms and fitting losses, maintains higher policy entropy, and achieves the highest evaluation reward. It also keeps the KL close to zero and has a zero reported $+\infty$ KL rate in all three environments.

**$Q$-value targets.** As shown in Figure 8, the effect of the SDO is more pronounced for $Q$-value targets because the state-value component introduces an additional action-independent, state-dependent offset. Concretely, for a minibatch $\mathcal B$, the implementation minimizes the actor objective

$$
\mathcal L_{\mathrm{actor}}^{Q}(\boldsymbol{\theta}) = \frac{1}{2|\mathcal B|} \sum_{t\in\mathcal B} \left( \Delta z_{\boldsymbol{\theta}}^{s_t}(a_t) - c_{\boldsymbol{z}_{\boldsymbol{\theta}}}(s_t) - \eta\,\widetilde Q_t^\lambda \right)^2 - \frac{c_{\mathrm{ent}}}{|\mathcal B|} \sum_{t\in\mathcal B} \mathcal H\!\left(\pi_{\boldsymbol{\theta}}(\cdot| s_t)\right), \tag{79}
$$

where $\Delta z_{\boldsymbol{\theta}}^s(a) = z_{\boldsymbol{\theta}}^s(a)-z_{\boldsymbol{\theta}_{\mathrm{old}}}^s(a)$. The sampled $Q$-value target is the standardized TD$(\lambda)$ return, $\widehat Q_t^\lambda = V_{\boldsymbol{\theta}_{\mathrm{old}}}(s_t) + \sum_{l\geq 0}(\gamma\lambda)^l\delta_{t+l}, \delta_t = r_t+\gamma V_{\boldsymbol{\theta}_{\mathrm{old}}}(s_{t+1}) -V_{\boldsymbol{\theta}_{\mathrm{old}}}(s_t), \widetilde Q_t^\lambda = \frac{\widehat Q_t^\lambda-\mu_{\mathcal B}} {\sigma_{\mathcal B}+10^{-8}},$ with the sum truncated at episode or rollout boundaries. The optimal SDO is computed exactly as $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^{\star}(s) = \sum_{a\in\mathcal A} \pi_{\boldsymbol{\theta}_{\mathrm{old}}}(a| s) \Delta z_{\boldsymbol{\theta}}^s(a).$

For comparison, zero and uniform centering use $c(s)=0$ and $c(s)=|\mathcal A|^{-1}\sum_a\Delta z_{\boldsymbol{\theta}}^s(a)$, respectively. In particular, using a $Q$-value target with zero offset recovers negative-entropy AMPO (Alfano et al. 2023). This variant exhibits large gradient norms and fitting losses, rapid entropy collapse, and low evaluation reward across the three environments. Uniform centering reduces the scale of the gradients and losses and preserves more entropy, but it remains less stable than $c_{\boldsymbol{z}_{\boldsymbol{\theta}}}^\star(s)$ and obtains lower reward. These results show that optimizing the SDO removes fitting pressure associated only with the selected logit representative and improves the stability of the finite-sample update.

### C.4 Sensitivity to $\eta$ on Atari and Procgen

The main Atari and Procgen results use $\eta=1$ for every game. To measure the sensitivity to this choice, we train LOCAL with $\eta\in\{0.1,1,10\}$ on two Procgen games (Bossfight, Coinrun) and three Atari games (Breakout, Qbert, Seaquest), keeping all other hyperparameters as in Table 5. Figure 9 reports the evaluation return, the policy entropy, and the KL divergence between the policies before and after each update.

The step size $\eta$ controls how far each update moves the policy. A larger $\eta$ gives a lower policy entropy on all five games and, in most cases, a larger KL divergence per update, which matches its role as the step size of the state-wise mirror-descent update in Definition 1. The exception is $\eta=10$ on Breakout, where the KL divergence fluctuates over several orders of magnitude once the entropy is close to zero. With $\eta=0.1$ the updates are small, and the return is below that of $\eta=1$ on four of the five games. With $\eta=10$ the entropy falls sharply within the first few million steps and stays well below that of $\eta=1$. The return then matches $\eta=1$ on Coinrun, where it also rises faster, and has a lower mean on the other four games. The default $\eta=1$ gives the highest or tied-highest return on four games, while $\eta=0.1$ is higher on Seaquest.

> **Figure 9.** Sensitivity of LOCAL to $\eta$ on Procgen (Bossfight, Coinrun) and Atari (Breakout, Qbert, Seaquest). Rows show the evaluation return, the policy entropy, and the KL divergence between the policies before and after each update on a logarithmic scale. Curves are means over seeds and shaded regions are one standard deviation.

### C.5 Additional Results for SDO Ablation in RLHF

> **Figure 10.** SDO and step-size ablation for RLHF training of Llama-3.2-3B-Instruct. From left to right, the panels show mean reward, policy entropy, KL loss, mean response length, and final reward at training step $200$. Colors distinguish zero offset, uniform centering, and the Top-$K$ SDO, while line styles and markers indicate $\eta\in\{0.01,0.1,1,10\}$. The reward panel uses a split vertical axis to display both successful runs and collapsed runs. The horizontal dotted line in the response-length panel indicates the maximum response length of $128$ tokens.

Figure 10 complements the RLVR ablation in the main text by testing the three SDO choices over a wide range of step sizes in RLHF. The Top-$K$ SDO consistently achieves the highest final reward and remains stable as $\eta$ increases, reaching rewards of $14.1$ and $13.7$ at $\eta=1$ and $\eta=10$, respectively. In contrast, zero offset and uniform centering become unstable at larger step sizes, accompanied by rapidly increasing entropy and KL loss and more variable response lengths.

This sensitivity is consistent with Proposition 2. The optimal SDO removes the action-independent logit component and preserves the state-wise Fisher geometry of the fitting residual. Zero offset and uniform centering introduce additional rank-one terms into the residual geometry, whose effect becomes more pronounced as the target displacement grows with $\eta$. The results therefore indicate that the optimal offset substantially widens the range of usable step sizes in RLHF.

### C.6 Additional Results for Top-$K$ Approximation Ablation

**Table 17.** Empirical relative centering error $\widehat R_K$ associated with $\Delta_K^2$ in Equation (60), together with the corresponding normalized range-based upper bound. All entries are percentages.

| $K$ | Checkpoint transition $100{\rightarrow}200$ | Checkpoint transition $200{\rightarrow}300$ | Checkpoint transition $300{\rightarrow}400$ | Checkpoint transition $400{\rightarrow}468$ | Aggregate $\widehat R_K$ | Upper bound Bound |
|:---|:---|:---|:---|:---|:---|:---|
| 16 | 0.10460 | 0.08648 | 0.10235 | 0.08453 | 0.09523 | 15.864 |
| 32 | 0.03015 | 0.02433 | 0.02969 | 0.02640 | 0.02776 | 4.003 |
| 64 | 0.01076 | 0.00955 | 0.01032 | 0.01039 | 0.01026 | 1.315 |
| 128 | 0.00476 | 0.00537 | 0.00453 | 0.00551 | 0.00501 | 0.576 |
| 256 | 0.00243 | 0.00346 | 0.00249 | 0.00325 | 0.00288 | 0.302 |

Equation (60) reduces the additional residual caused by Top-$K$ to the centering error $(c_k^K(s)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s))^2/\eta^2$. To measure this term independently of the advantage scale, we evaluate the scale-free ratio

$$
\widehat R_K \coloneqq \frac{\sum_{k,s}(c_k^K(s)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s))^2} {\sum_{k,s}\mathbb{E}_{a\sim\pi_k(\cdot| s)} \!\left[(\delta z_k^s(a)-c_{\boldsymbol{z}_{\boldsymbol{\theta}_{k+1}}}^\star(s))^2\right]}, \qquad \delta z_k^s(a)\coloneqq z_{\boldsymbol{\theta}_{k+1}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a),
$$

for which the factor $\eta^{-2}$ cancels. We compute this quantity from full-vocabulary logits on $288{,}936$ fixed MATH-500 states across four saved checkpoint transitions of the same trajectory. As shown in Table 17, $\widehat R_K$ decreases from $0.095\%$ at $K=16$ to $0.0029\%$ at $K=256$, supporting the prediction that the Top-$K$ contribution $\Delta_K^2$ is small relative to the intrinsic logit-update scale. The range-based upper bound is approximately $10^2$ times larger, illustrating that it is conservative in practice.

### C.7 Additional Results on Curvature Estimation Comparison with REBEL (Gao et al. 2024)

**Curvature induced by sampled-pair regression.** To isolate the effect of sampled pairing, we apply the paired-regression construction of REBEL (Gao et al. 2024) to token actions at a shared prefix, rather than to complete responses. Fix a state $s$ and draw $a,b$ independently from $\pi_{\boldsymbol{\theta}_k}(\cdot| s)$. With the overall loss scale matched to LOCAL, consider

$$
\ell_{\mathrm{pair}}^s(\boldsymbol{z}_{\boldsymbol{\theta}};a,b) =\frac14\left[ \log\frac{\pi_{\boldsymbol{\theta}}(a| s)}{\pi_{\boldsymbol{\theta}_k}(a| s)} -\log\frac{\pi_{\boldsymbol{\theta}}(b| s)}{\pi_{\boldsymbol{\theta}_k}(b| s)} -\eta\bigl(A^{\pi_{\boldsymbol{\theta}_k}}(s,a)-A^{\pi_{\boldsymbol{\theta}_k}}(s,b)\bigr) \right]^2. \tag{80}
$$

The softmax normalization terms cancel within each action pair:

$$
\log\frac{\pi_{\boldsymbol{\theta}}(a| s)}{\pi_{\boldsymbol{\theta}_k}(a| s)} -\log\frac{\pi_{\boldsymbol{\theta}}(b| s)}{\pi_{\boldsymbol{\theta}_k}(b| s)} =z_{\boldsymbol{\theta}}^s(a)-z_{\boldsymbol{\theta}_k}^s(a)-z_{\boldsymbol{\theta}}^s(b)+z_{\boldsymbol{\theta}_k}^s(b). \tag{81}
$$

Holding the old policy and advantage targets fixed, the logit-space Hessian is therefore

$$
\nabla_{\boldsymbol{z}_{\boldsymbol{\theta}}^s}^{2}\ell_{\mathrm{pair}}^s =\frac12(\mathbf e_a-\mathbf e_b)(\mathbf e_a-\mathbf e_b)^\top, \tag{82}
$$

where $\mathbf e_a$ denotes the coordinate vector corresponding to action $a$. This identity also holds when the advantages are replaced by fixed estimates. For $m$ independent action pairs, the resulting curvature estimator satisfies

$$
\begin{align}
\widehat{\boldsymbol{F}}_{s,\mathrm{pair}} &=\frac{1}{2m}\sum_{i=1}^{m} (\mathbf e_{a_i}-\mathbf e_{b_i})(\mathbf e_{a_i}-\mathbf e_{b_i})^\top, \tag{83} \\
\mathbb E[\widehat{\boldsymbol{F}}_{s,\mathrm{pair}}] &=\operatorname{diag}(\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s) -\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s{\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s}^\top =\boldsymbol{F}_s. \tag{84}
\end{align}
$$

Thus, sampled-pair regression provides an unbiased estimate of the state-wise Fisher curvature, although a finite-sample realization generally differs from $\boldsymbol{F}_s$.

**Bias introduced by Top-$K$ centering.** Top-$K$ LOCAL generally introduces a curvature bias by approximating the old-policy center. Let $\mathcal T_{k,s}^K$ contain the $K$ most probable actions under $\pi_{\boldsymbol{\theta}_k}(\cdot| s)$, and define $\alpha_k^K(s)=\sum_{a\in\mathcal T_{k,s}^K}\pi_{\boldsymbol{\theta}_k}(a| s), \widetilde{\pi}_{\boldsymbol{\theta}_k}^{K}(a| s) =\frac{\pi_{\boldsymbol{\theta}_k}(a| s)\mathbf 1\{a\in\mathcal T_{k,s}^K\}}{\alpha_k^K(s)}.$ Write $\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K}$ for the corresponding probability vector. For $n$ independent action samples, the Top-$K$ curvature estimator is

$$
\begin{align}
\widehat{\boldsymbol{F}}_{s,K} &=\frac1n\sum_{i=1}^{n} (\mathbf e_{a_i}-\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K}) (\mathbf e_{a_i}-\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K})^\top, \tag{85} \\
\mathbb E[\widehat{\boldsymbol{F}}_{s,K}] &=\boldsymbol{F}_s+ (\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s-\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K}) (\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s-\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K})^\top. \tag{86}
\end{align}
$$

**Curvature estimation error.** For independent samples $a_i\sim\pi_{\boldsymbol{\theta}_k}(\cdot\mid s)$, exact centering gives $\widehat{\boldsymbol{F}}_{s,\mathrm{LOCAL}}=\frac1n\sum_{i=1}^n(\mathbf e_{a_i}-\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s)(\mathbf e_{a_i}-\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s)^\top$. For a fixed logit direction $\boldsymbol{v}$, independent of the action samples, the estimation errors at a matched budget of $n=2m$ old-policy action samples satisfy

$$
\begin{aligned}
\mathbb E\!\left[\left(\boldsymbol{v}^\top(\widehat{\boldsymbol{F}}_{s,\mathrm{pair}}-\boldsymbol{F}_s)\boldsymbol{v}\right)^2\right] &= \mathbb E\!\left[\left(\boldsymbol{v}^\top(\widehat{\boldsymbol{F}}_{s,\mathrm{LOCAL}}-\boldsymbol{F}_s)\boldsymbol{v}\right)^2\right] +\frac{2}{n}(\boldsymbol{v}^\top\boldsymbol{F}_s\boldsymbol{v})^2, \\
\mathbb E\!\left[\left(\boldsymbol{v}^\top(\widehat{\boldsymbol{F}}_{s,K}-\boldsymbol{F}_s)\boldsymbol{v}\right)^2\right] &= \operatorname{Var}\!\left(\boldsymbol{v}^\top\widehat{\boldsymbol{F}}_{s,K}\boldsymbol{v}\right) +\left[\boldsymbol{v}^\top(\boldsymbol{\pi}_{\boldsymbol{\theta}_k}^s-\widetilde{\boldsymbol{\pi}}_{\boldsymbol{\theta}_k}^{s,K})\right]^4.
\end{aligned} \tag{87}
$$

Exact centering therefore has lower estimation variance than sampled pairing. Top-$K$ centering can retain this advantage when its squared curvature bias is smaller than its variance reduction relative to sampled pairing. We examine this trade-off empirically below.

**Experimental comparison.** We test whether analytically computing the SDO improves curvature estimation over sampled pairing at a fixed action-sample budget, and whether Top-$K$ centering retains this advantage. We use $S=256$ fixed prefixes, taking two from each of 128 MATH500 problems. These prefixes are generated by the same frozen Llama-3.2-3B-Instruct checkpoint $\pi_{\boldsymbol{\theta}_0}$ used to evaluate curvature and sample actions. For each prefix $s$, we fix $D=16$ random logit directions $\boldsymbol{v}_{s,j}$, remove their uniform component, and normalize them to unit Euclidean norm. We compute the exact directional curvature by summing over the full vocabulary:

$$
\boldsymbol{v}_{s,j}^\top\boldsymbol{F}_s\boldsymbol{v}_{s,j} = \sum_{a\in\mathcal A}\pi_{\boldsymbol{\theta}_0}(a\mid s) \left(v_{s,j}(a)-\sum_{b\in\mathcal A}\pi_{\boldsymbol{\theta}_0}(b\mid s)v_{s,j}(b)\right)^2, \tag{88}
$$

where $\boldsymbol{F}_s=\operatorname{diag}(\boldsymbol{\pi}_{\boldsymbol{\theta}_0}^s)-\boldsymbol{\pi}_{\boldsymbol{\theta}_0}^s{\boldsymbol{\pi}_{\boldsymbol{\theta}_0}^s}^\top$.

Exact-center LOCAL and Top-$K$ LOCAL use $n\in\{4,16,32,128,256\}$ actions sampled independently with replacement from the full distribution $\pi_{\boldsymbol{\theta}_0}(\cdot\mid s)$. We consider two paired baselines: $n/2$ pairs using the same total of $n$ actions, and $n$ pairs using twice as many actions. Each prefix and budget combination is resampled $R=1000$ times, with action samples shared among methods at matched budgets. For each method, let $\widehat{\boldsymbol{F}}_s^{(r)}$ denote its curvature estimate in repetition $r$. We report the NMSE

$$
\operatorname{NMSE} = \frac{ \displaystyle\sum_{s=1}^{S}\sum_{j=1}^{D} \frac1R\sum_{r=1}^{R} \left( \boldsymbol{v}_{s,j}^\top\widehat{\boldsymbol{F}}_s^{(r)}\boldsymbol{v}_{s,j} -\boldsymbol{v}_{s,j}^\top\boldsymbol{F}_s\boldsymbol{v}_{s,j} \right)^2 }{ \displaystyle\sum_{s=1}^{S}\sum_{j=1}^{D} \left(\boldsymbol{v}_{s,j}^\top\boldsymbol{F}_s\boldsymbol{v}_{s,j}\right)^2 }. \tag{89}
$$

**Table 18.** Normalized directional curvature MSE over 16 fixed random directions per prefix. Lower is better. All LOCAL variants use $n$ sampled token actions per prefix. The paired estimators use $n/2$ pairs at the matched budget and $n$ pairs at the doubled budget.

| Method | $n=4$ | $n=16$ | $n=32$ | $n=128$ | $n=256$ |
|:---|:---|:---|:---|:---|:---|
| Exact-center LOCAL | 0.451328 | 0.113124 | 0.056782 | 0.014187 | 0.007093 |
| Top-$16$ LOCAL | 0.454303 | 0.113839 | 0.057139 | 0.014283 | 0.007145 |
| Top-$32$ LOCAL | 0.452469 | 0.113392 | 0.056916 | 0.014221 | 0.007111 |
| Top-$64$ LOCAL | 0.451859 | 0.113248 | 0.056844 | 0.014203 | 0.007101 |
| Pairwise ($n$ samples) | 0.953183 | 0.239578 | 0.119826 | 0.029901 | 0.014969 |
| Pairwise ($2n$ samples) | 0.477137 | 0.119826 | 0.060111 | 0.014969 | 0.007476 |

**Results.** At matched action-sample budgets, sampled pairing has approximately $2.1$ times the NMSE of exact-center LOCAL (Table 18). Even when pairing uses twice as many actions, exact centering retains $5.1\%$–$5.6\%$ lower NMSE in these measurements. All tested Top-$K$ variants remain within $0.8\%$ of exact centering and outperform both paired baselines, indicating that the approximation preserves most of the benefit of analytic SDO computation in this setting. This comparison isolates local curvature estimation error between LOCAL and token-level paired regression; it does not assess the training performance of the original response-level REBEL algorithm.

### C.8 Reinforcement Learning with Human Feedback

#### C.8.1 Evaluation with external reward models

The RLHF results above are measured with the reward model that is optimized during training. To check for reward over-optimization, we score responses from the final PPO and LOCAL checkpoints with two reward models that are not used in training, GRM-Llama3.2-3B and FsfairX-LLaMA3-RM-v0.1, alongside the training reward model. Responses are sampled for a fixed subset of the training prompts with the same generation settings as in training (Table 10), and each reward model scores them with its own chat template. Table 19 reports the paired difference between LOCAL and PPO on the same prompts, with confidence intervals from a bootstrap over prompts.

The advantage of LOCAL under the training reward model carries over to GRM-3B on most models, but under FsfairX-8B the differences are small and mixed in sign. GRM-3B is closely related to the training reward model, sharing its Llama-3.2-3B backbone and being fine-tuned on the preference dataset that seeds its training data, so FsfairX-8B is the more independent of the two. At the same time, LOCAL does not fall substantially below PPO under any reward model (by at most $0.12$ points, Table 19), so its higher training reward is not accompanied by a marked loss under the external ones. This evaluation is only a check for over-optimization and is not evidence that LOCAL improves RLHF performance over PPO.

**Table 19.** Paired difference between LOCAL and PPO in reward-model score, with 95% confidence intervals, followed by the share of comparisons won by LOCAL. Scores are raw reward-model outputs and are not comparable across columns.

| Model | Training RM | GRM-3B | FsfairX-8B |
|:---|:---|:---|:---|
| Llama-3.2-3B | $+0.38$ [$+0.06$, $+0.69$], 55.1% | $-0.01$ [$-0.14$, $+0.12$], 50.9% | $-0.07$ [$-0.15$, $+0.01$], 44.1% |
| Llama-3.1-8B | $+2.69$ [$+2.22$, $+3.14$], 72.5% | $+0.60$ [$+0.43$, $+0.78$], 64.7% | $+0.16$ [$+0.08$, $+0.25$], 54.6% |
| Qwen2.5-3B | $+2.60$ [$+2.25$, $+2.94$], 76.8% | $+0.35$ [$+0.21$, $+0.47$], 62.3% | $-0.12$ [$-0.20$, $-0.03$], 42.1% |
| Qwen2.5-7B | $+1.63$ [$+1.23$, $+2.03$], 64.9% | $+0.17$ [$+0.00$, $+0.33$], 55.0% | $-0.11$ [$-0.20$, $-0.03$], 44.3% |

#### C.8.2 Additional RLHF diagnostics

Figure 11 reports the per-model training dynamics of reward, entropy, KL loss, and response length. Across all four models, LOCAL maintains substantially higher entropy and generally achieves higher reward than PPO, while the KL loss and response length remain comparable.

> **Figure 11.** Per-model RLHF training diagnostics for PPO and LOCAL. Each row corresponds to one model, and the columns show raw reward, entropy, KL loss, and response length.

#### C.8.3 Representative RLHF Generations

We present representative RLHF generations where PPO and LOCAL use the same prompt and generation seed. We select positive-improvement cases near the median reward gain rather than the largest observed gains. The reward of each response is shown next to the corresponding method.

**Llama-3.1-8B.**

**Human:** What is the time difference between New York and Salt Lake City?

**Assistant:** 1 hour and 1 minute.

**Human:** Is Salt Lake City Central Time or Mountain Time?

**PPO** *Reward: 6.66*

Salt Lake City observes Mountain Time (MST). New York observes Eastern Time (EST). Therefore, Salt Lake City is 2 hours behind New York. Would you like to know the time difference as a straight hour difference or including the 1 minute difference I mentioned earlier? Clarification please!

**LOCAL** *Reward: 11.00*

Salt Lake City is Mountain Time (MT). It is not Central Time. During standard time, Salt Lake City is MT and New York is ET. When Daylight Saving Time (DST) is in effect, Salt Lake City is MDT and New York is EDT. The time difference with New York is 2 hours when DST is in effect. Note: Not all states observe DST, so this may not always apply—please verify DST status for specific locations.

**Qwen2.5-7B.**

**Human:** Does the container that a drink is in change the taste? I always think soda tastes better when its in a can.

**PPO** *Reward: 17.75*

The container can slightly affect taste due to factors like material flavor interaction, gas retention, and temperature. Cans often maintain carbonation and cooler temperatures better than bottles, which can enhance soda flavor. However, this effect is usually subtle. For most drinks, the primary factors affecting taste are ingredients, production methods, and storage conditions. To scientifically determine if container type changes taste, controlled sensory tests would be needed.

**LOCAL** *Reward: 21.12*

Whether it changes taste is debated among scientists & sommeliers. Factors influencing perception include container material, temperature, oxygen exposure & carbonation level rather than merely being in a can. Some studies suggest cans might preserve carbonation better. Personal preference also plays a big role. To test this, try blind tasting sessions controlling variables like temperature and storage.

### C.9 Reinforcement Learning with Verifiable Rewards

#### C.9.1 Per-task general capabilities of the RLVR runs

**Table 20.** Per-task general capabilities of the RLVR runs in Table 2. Avg. (3 tasks) is the General Avg. in Table 2, which counts HotpotQA once as the mean of EM and F1, and Avg. (4 scores) is the mean of the four columns. Entries follow Table 2.

| Model | Adv. | Method | GPQA | MMLU Pro | HotpotQA EM | HotpotQA F1 | Avg. (3 tasks) | Avg. (4 scores) |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Llama-3.2-3B | Base | Base | 20.03 | 28.04 | 35.73 | 49.70 | 30.26 | 33.38 |
| Llama-3.2-3B | PPO | PPO | 26.55$_{\pm 1.37}$ | **33.98**$_{\pm 1.20}$ | 34.81$_{\pm 3.42}$ | 49.74$_{\pm 2.16}$ | 34.27$_{\pm 0.94}$ | 36.27$_{\pm 1.36}$ |
| Llama-3.2-3B | PPO | LOCAL | **27.22**$_{\pm 1.72}$ | 31.92$_{\pm 1.09}$ | **37.55**$_{\pm 1.39}$ | **51.65**$_{\pm 1.96}$ | **34.58**$_{\pm 0.42}$ | **37.09**$_{\pm 0.27}$ |
| Llama-3.2-3B | GRPO | GRPO | **26.43**$_{\pm 0.88}$ | **35.50**$_{\pm 0.63}$ | 33.81$_{\pm 2.93}$ | 47.51$_{\pm 3.24}$ | 34.20$_{\pm 0.84}$ | 35.81$_{\pm 1.39}$ |
| Llama-3.2-3B | GRPO | LOCAL | 25.81$_{\pm 0.92}$ | 35.08$_{\pm 0.22}$ | **35.64**$_{\pm 0.88}$ | **49.25**$_{\pm 1.24}$ | **34.45**$_{\pm 0.52}$ | **36.45**$_{\pm 0.62}$ |
| Llama-3.1-8B | Base | Base | 26.45 | 36.04 | 48.50 | 63.29 | 39.46 | 43.57 |
| Llama-3.1-8B | PPO | PPO | 28.27$_{\pm 0.11}$ | **38.53**$_{\pm 0.30}$ | 48.77$_{\pm 0.13}$ | 63.59$_{\pm 0.17}$ | **41.00**$_{\pm 0.16}$ | 44.79$_{\pm 0.16}$ |
| Llama-3.1-8B | PPO | LOCAL | **28.39**$_{\pm 0.67}$ | 38.26$_{\pm 0.05}$ | **48.92**$_{\pm 0.15}$ | **63.76**$_{\pm 0.18}$ | 40.99$_{\pm 0.22}$ | **44.83**$_{\pm 0.19}$ |
| Llama-3.1-8B | GRPO | GRPO | 28.49$_{\pm 0.54}$ | 40.02$_{\pm 0.11}$ | 49.17$_{\pm 0.03}$ | 64.00$_{\pm 0.07}$ | 41.70$_{\pm 0.21}$ | 45.42$_{\pm 0.15}$ |
| Llama-3.1-8B | GRPO | LOCAL | **28.52**$_{\pm 0.76}$ | **40.14**$_{\pm 0.07}$ | **49.21**$_{\pm 0.12}$ | **64.11**$_{\pm 0.14}$ | **41.78**$_{\pm 0.26}$ | **45.50**$_{\pm 0.22}$ |
| Qwen2.5-3B | Base | Base | 27.82 | 38.43 | 40.93 | 53.95 | 37.89 | 40.28 |
| Qwen2.5-3B | PPO | PPO | 29.02$_{\pm 0.27}$ | **38.69**$_{\pm 0.08}$ | 40.90$_{\pm 0.15}$ | 53.83$_{\pm 0.18}$ | 38.36$_{\pm 0.08}$ | 40.61$_{\pm 0.06}$ |
| Qwen2.5-3B | PPO | LOCAL | **29.48**$_{\pm 0.60}$ | 38.67$_{\pm 0.08}$ | **40.92**$_{\pm 0.18}$ | **53.84**$_{\pm 0.22}$ | **38.51**$_{\pm 0.28}$ | **40.73**$_{\pm 0.26}$ |
| Qwen2.5-3B | GRPO | GRPO | 29.31$_{\pm 0.48}$ | 40.58$_{\pm 0.85}$ | 40.55$_{\pm 0.96}$ | 53.38$_{\pm 0.93}$ | 38.95$_{\pm 0.28}$ | 40.95$_{\pm 0.43}$ |
| Qwen2.5-3B | GRPO | LOCAL | **29.74**$_{\pm 0.31}$ | **41.15**$_{\pm 0.60}$ | **42.51**$_{\pm 1.76}$ | **56.34**$_{\pm 2.14}$ | **40.11**$_{\pm 0.69}$ | **42.44**$_{\pm 0.98}$ |
| Qwen2.5-7B | Base | Base | 33.04 | 42.56 | 49.08 | 62.47 | 43.79 | 46.79 |
| Qwen2.5-7B | PPO | PPO | 33.43$_{\pm 0.97}$ | 42.34$_{\pm 0.38}$ | **49.22**$_{\pm 0.07}$ | **62.63**$_{\pm 0.07}$ | 43.90$_{\pm 0.41}$ | 46.90$_{\pm 0.31}$ |
| Qwen2.5-7B | PPO | LOCAL | **33.86**$_{\pm 0.94}$ | **42.61**$_{\pm 0.10}$ | 49.13$_{\pm 0.06}$ | 62.53$_{\pm 0.06}$ | **44.10**$_{\pm 0.34}$ | **47.03**$_{\pm 0.26}$ |
| Qwen2.5-7B | GRPO | GRPO | **33.61**$_{\pm 0.04}$ | 42.11$_{\pm 0.11}$ | **49.26**$_{\pm 0.03}$ | **62.67**$_{\pm 0.06}$ | **43.90**$_{\pm 0.03}$ | **46.91**$_{\pm 0.02}$ |
| Qwen2.5-7B | GRPO | LOCAL | 32.80$_{\pm 0.86}$ | **42.65**$_{\pm 0.06}$ | 49.21$_{\pm 0.04}$ | 62.62$_{\pm 0.03}$ | 43.79$_{\pm 0.32}$ | 46.82$_{\pm 0.25}$ |

#### C.9.2 Additional RLVR diagnostics

Figure 12 and Figure 13 reports the per-model training dynamics of training reward, validation accuracy, entropy, KL loss, and response length.

> **Figure 12.** Per-model RLVR training diagnostics for PPO and LOCAL. Each row corresponds to one model, and the columns show training reward, validation accuracy, entropy, KL loss, and response length.

> **Figure 13.** Per-model RLVR training diagnostics for GRPO and LOCAL. Each row corresponds to one model, and the columns show training reward, validation accuracy, entropy, KL loss, and response length.

#### C.9.3 Regression Loss of LOCAL in RLVR Training

Figure 14 shows the actor loss of LOCAL during RLVR training for the eight settings of Table 2. With GRPO advantages, the loss decreases over training on three models and stays roughly flat on Qwen2.5-7B. With PPO advantages, it rises early in training and then decreases on three models, and stays roughly flat on Llama-3.1-8B. For the LOCAL’s regression loss in this training setting, each minibatch is used for a single optimizer step, so the loss is computed against a new target $\eta\hat{A}$ at every step and largely follows the scale of the advantage estimates, consistent with its different level across settings. It therefore does not by itself measure how closely the logits approach a fixed target.

> **Figure 14.** Regression loss of LOCAL during RLVR training. The top row uses PPO advantages and the bottom row GRPO advantages, and columns correspond to the four models. Curves are means over three seeds, and shaded regions show one standard deviation across seeds.

#### C.9.4 Representative RLVR Generations

**Llama-3.1-8B (GRPO advantages).**

**Human:** Pat is to select six cookies from a tray containing only chocolate chip, oatmeal, and peanut butter cookies. There are at least six of each of these three kinds of cookies on the tray. How many different assortments of six cookies can be selected? (Note that cookies of the same type are not distinguishable.) Let us think step by step and output the final answer within `\boxed{}`.

**GRPO** *Reward: 0*

**Step 1:** First, we need to understand the problem and the nature of selecting the cookies. Pat is selecting six cookies from a tray that contains only chocolate chip, oatmeal, and peanut butter cookies. There are at least six of each kind of cookie on the tray.

**Step 2:** Since the problem is asking for different assortments of six cookies, we need to determine all the possible combinations that can be made from these three types of cookies.

**Step 3:** To break this down, we’ll consider the possible numbers of each type of cookie Pat can select. We’ll use the variable x to represent the number of cookies of one type, y for another type, and z for the third type, and their sums will add up to 6 (since Pat is selecting six cookies in total).

**Step 4:** We need to consider all integer solutions to the equation x + y + z = 6, where x, y, and z are nonnegative integers. However, since we know there are at least six of each type of cookie, we should focus on the combinations of (x, y, z) that satisfy this condition.

**Step 5:** We can approach this by listing out all the possible combinations that satisfy the conditions. Since the cookies of the same type are not distinguishable, the order does not matter.

**Step 6:** The possible combinations can be (6,0,0), (0,6,0), (0,0,6), (5,1,0), (5,0,1), (1,5,0), (0,5,1), (1,0,5), (0,1,5), (4,2,0), (4,0,2), (2,4,0), (0,4,2), (2,0,4), (0,2,4), (4,1,1), (1,4,1), (1,1,4), (3,3,0), (3,0,3), (0,3,3), (3,2,1), (3,1,2), (2,3,1), (1,3,2), (2,1,3), (1,2,3).

**Step 7:** Counting the number of combinations, we find that there are 21 possible ways to select the cookies.

The final answer is: $\boxed{21}$

**LOCAL** *Reward: 1*

**Step 1:** First, we need to understand the problem. Pat has to select six cookies from a tray that contains only chocolate chip, oatmeal, and peanut butter cookies. Each type of cookie is indistinguishable from the others within its kind. **Step 2:** The problem asks for the number of different assortments of six cookies that Pat can select. To solve this, we’ll use a stars-and-bars approach to represent the selection of cookies. **Step 3:** Since we want to select 6 cookies out of 18 total cookies (as we have 6 of each kind and there are three kinds), we can represent the selection by placing 6 stars and 2 bars in a line, which separates the three types of cookies. **Step 4:** This gives us a total of 8 positions to fill: 6 for the stars (representing the cookies) and 2 for the bars (representing the separation between the types of cookies). **Step 5:** We need to calculate the number of ways to arrange 6 stars and 2 bars in a line, as this corresponds to the number of different selections of cookies. **Step 6:** To find the number of arrangements, we can use combinations. The number of ways to arrange the stars and bars is given by the combination formula $\binom{n}{k} = \frac{n!}{k!(n-k)!}$, where n is the total number of objects (in this case, 8) and k is the number of stars (also 6). **Step 7:** Plugging these values into the combination formula, we get $\binom{8}{6} = \frac{8!}{6!(8-6)!}$. **Step 8:** Calculating this, we get $\binom{8}{6} = \frac{8 \times 7}{2 \times 1}$. **Step 9:** Simplifying further, we get $\binom{8}{6} = 28$. **Step 10:** Therefore, there are 28 different assortments of six cookies that Pat can select.

The final answer is: $\boxed{28}$
