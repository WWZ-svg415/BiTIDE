# Theoretical Analysis of BiTIDE

**A target-domain risk upper bound for bidirectional time–frequency / deep feature interaction**

## Notation

| Symbol                                                                                             | Meaning                                                                                                                                                        |
| -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| $T$                                                                                                | Number of time steps in a degradation segment                                                                                                                  |
| $Z_t^{d}\in\mathbb{R}^{m}$                                                                         | Deep-feature representation at time $t$                                                                                                                        |
| $\tilde{Z}_t^{w}\in\mathbb{R}^{m}$                                                                 | Frequency-importance-weighted time–frequency representation at time $t$                                                                                        |
| $r^t\in\mathbb{R}^{m}$                                                                             | Complete degradation representation at time $t$ in the shared latent space                                                                                     |
| $\Delta Z_t^{d}=Z_{t+1}^{d}-Z_t^{d}$                                                               | Deep-branch feature change between consecutive steps                                                                                                           |
| $\Delta\tilde{Z}_t^{w}=\tilde{Z}_{t+1}^{w}-\tilde{Z}_t^{w}$                                        | Weighted time–frequency feature change between consecutive steps                                                                                               |
| $\Delta r^t=r^{t+1}-r^t$                                                                           | Change of the complete degradation representation                                                                                                              |
| $\mathcal{L}_{\mathrm{trend}}=\frac{1}{T}\sum_{t=1}^{T}\|\Delta Z_t^{d}-\Delta\tilde{Z}_t^{w}\|^2$ | Trend-consistency loss                                                                                                                                         |
| $\mathcal{L}_{\mathrm{enh}}=\frac{1}{T}\sum_{t=1}^{T}\|\mu_t^{d}-\mu_t^{w}\|^2$                    | BYOL enhancement (projection-alignment) loss; $\mu$ denotes projected representations                                                                          |
| $\kappa_{\mathrm{enh}}>0$                                                                          | Non-degeneracy constant of the BYOL projection mapping                                                                                                         |
| $\varepsilon_d$                                                                                    | Bound on the average approximation error of the deep branch w.r.t. representation evolution                                                                    |
| $\varepsilon_w$                                                                                    | Bound on the initial time–frequency representation error w.r.t. $r^1$                                                                                          |
| $\varepsilon_g$                                                                                    | Bound on the regression-head approximation error w.r.t. the ideal mapping $g^\ast$                                                                             |
| $C_T$, $C$                                                                                         | Positive constants absorbing $T$-dependent factors and all preceding coefficients                                                                              |
| $\mathcal{R}_S,\mathcal{R}_T$                                                                      | Source and target domain distributions; $\mathcal{R}_T(h)$ denotes the squared risk of predictor $h$ on the target domain (context distinguishes the two uses) |
| $g:\mathbb{R}^{m}\to\mathbb{R}$                                                                    | Final $L$-Lipschitz regression head; $g^\ast$ is the ideal regression mapping, $y_t=g^\ast(r^t)$                                                               |
| $D(\mathcal{R}_S,\mathcal{R}_T)$                                                                   | Source–target distribution discrepancy; in the proof written as $\lambda\,\mathrm{disc}(\mathcal{P}_S,\mathcal{P}_T)$, $\lambda>0$                             |

*Indexing note.* As in the source notes, sums run over $t=1,\dots,T$ while consecutive-difference definitions involve $t+1$; restricting the sums to $T-1$ steps changes only constants absorbed into $C_T$.

---

## 1. Motivation

Beyond the empirical evaluation on each dataset, we consider it important to derive a target-domain risk upper bound for the proposed BiTIDE mechanism in theory. Because the Enhancement and Feedback operations act on the feature space rather than directly on the RUL predictions, we first analyze how the bidirectional interaction limits the **degradation-representation bias**. We then convert this representation bias into **target-domain regression risk** using the Lipschitz continuity of the regression head in the domain-adversarial network, and finally derive the risk upper bound of BiTIDE.

---

## 2. Problem Setup

Let a target-domain sample follow distribution $\mathcal{R}_T$, with input signal $x_t$ and true remaining useful life $y_t$. The squared risk of a predictor $h$ on the target domain is

$$
\mathcal{R}_T(h)=\mathbb{E}_{(x_t,y_t)\sim\mathcal{R}_T}\!\left[\big(h(x_t)-y_t\big)^2\right].
$$

To keep the notation consistent and avoid repetition, we continue to use the symbols and definitions of Section 2 of the paper without restating them.

---

## 3. Main Results

### Lemma 1 — Trend consistency bounds the deviation of the overall feature trajectory

The average deviation between the deep-feature trajectory and the frequency-importance-weighted time–frequency trajectory satisfies

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|Z_t^{d}-\tilde{Z}_t^{w}\big\|^2
\;\le\;
2\big\|Z_1^{d}-\tilde{Z}_1^{w}\big\|^2 + C_T\,\mathcal{L}_{\mathrm{trend}}.
$$

Lemma 1 states that the deviation between the two branches over the whole degradation process is governed jointly by the **initial feature discrepancy** and the **trend-consistency loss**. Therefore, when the initial discrepancy and $\mathcal{L}_{\mathrm{trend}}$ are small, the trajectory deviation of the two branches is bounded throughout degradation. *(Proof in Appendix A.)*

### Lemma 2 — Feedback bounds the time–frequency representation bias

Let $r^t$ denote the complete degradation representation at time $t$ in the shared latent space. Since a deep network can learn the life-decay process from real operating sequences, assume that the average approximation error of the deep branch w.r.t. the evolution of the complete representation is bounded:

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|\Delta^t-\Delta r^t\big\|^2 \le \varepsilon_d ,
\qquad \Delta^t \equiv \Delta Z_t^{d}.
$$

Assume further that the time–frequency branch has bounded representation error w.r.t. the complete degradation state at the beginning of the degradation segment:

$$
\big\|\tilde{Z}_1^{w}-r^1\big\|^2 \le \varepsilon_w .
$$

Then the feedback-corrected time–frequency representation satisfies

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|\tilde{Z}_t^{w}-r^t\big\|^2
\;\le\;
2\varepsilon_w + 2C_T\,\mathcal{L}_{\mathrm{trend}} + 2\varepsilon_d .
$$

Lemma 2 shows that Feedback injects the degradation dynamics learned by the deep branch into the time–frequency space. The time–frequency representation therefore preserves its multi-scale frequency structure while moving closer to the true degradation trajectory. *(Proof in Appendix B.)*

### Lemma 3 — Enhancement and Feedback jointly bound the deep-representation bias

Under the conditions of Lemma 2, after the Enhancement and Feedback operations, the average approximation error of the deep representation w.r.t. the complete degradation representation satisfies

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|Z_t^{d}-r^t\big\|^2
\;\le\;
2\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}}
+4\varepsilon_w
+4C_T\,\mathcal{L}_{\mathrm{trend}}
+4\varepsilon_d .
$$

Lemma 3 shows that this approximation error is mainly governed jointly by the Enhancement loss and the trend-consistency loss. The proof reveals the following mechanism: Feedback first uses the degradation-evolution information extracted by the deep branch to correct the time–frequency representation; Enhancement then injects the corrected, informative time–frequency patterns into the deep branch. Together they form a synergistic process of *time–frequency representation correction → deep-feature absorption*. *(Proof in Appendix C.)*

### Theorem 1 — Risk upper bound of the bidirectional interaction mechanism

To link the representation bias to the regression error, let the final regression head be $g:\mathbb{R}^{m}\to\mathbb{R}$, satisfying the $L$-Lipschitz condition

$$
|g(z_1)-g(z_2)|\le L\|z_1-z_2\|,
\qquad \forall z_1,z_2\in\mathbb{R}^{m}.
$$

Lipschitz continuity means that a change in the output of the head is bounded by a linear amplification of the change in its input. This assumption guarantees that when the deep features approach the true degradation representation, the predictions also approach the true RUL. Let the true remaining useful life further satisfy $y_t=g^\ast(r^t)$, where $g^\ast$ is the ideal regression mapping, and assume that the learned regression head has bounded approximation error w.r.t. $g^\ast$:

$$
\frac{1}{T}\sum_{t=1}^{T}\big(g(r^t)-g^\ast(r^t)\big)^2 \le \varepsilon_g .
$$

Then, in the cross-domain setting, the squared target risk obeys

$$
\mathcal{R}_T(g\circ f_d)
\;\le\;
C\Big(\mathcal{L}_{\mathrm{enh}}
+\mathcal{L}_{\mathrm{trend}}
+\varepsilon_d
+\varepsilon_w
+\varepsilon_g
+D(\mathcal{R}_S,\mathcal{R}_T)\Big),
$$

where $C$ is a positive constant and $D(\mathcal{R}_S,\mathcal{R}_T)$ denotes the distribution discrepancy between the source and target domains.

Theorem 1 shows that the target-domain risk of the proposed bidirectional interaction mechanism is governed jointly by the Enhancement loss, the trend-consistency loss, the regression approximation error, and the cross-domain distribution discrepancy. Smaller Enhancement and trend-consistency losses mean that the deep branch absorbs informative time–frequency patterns more fully and maintains a degradation trend consistent with the time–frequency branch, thereby lowering the target-domain risk upper bound. *(Proof in Appendix D.)*

Furthermore, this result shows that BiTIDE does **not** simply fuse time–frequency features into a deep network: Feedback first corrects the time–frequency representation, Enhancement then improves the deep representation, and together they reduce the target-domain regression risk. Since the mechanism-representation errors in the analysis do not depend on a specific wavelet model, the analysis also extends to other collaborative frameworks combining mechanistic models with deep models.

---

## Appendix A — Proof of Lemma 1

Define the feature changes between consecutive steps as $\Delta Z_t^{d}=Z_{t+1}^{d}-Z_t^{d}$ and $\Delta\tilde{Z}_t^{w}=\tilde{Z}_{t+1}^{w}-\tilde{Z}_t^{w}$, $t=1,2,\dots,T$. The trend-consistency loss is

$$
\mathcal{L}_{\mathrm{trend}}
=\frac{1}{T}\sum_{t=1}^{T}\big\|\Delta Z_t^{d}-\Delta\tilde{Z}_t^{w}\big\|^2 .
$$

Let the feature discrepancy at time $t$ be $e_t=Z_t^{d}-\tilde{Z}_t^{w}$. By the consecutive-difference definition,

$$
Z_t^{d}=Z_1^{d}+\sum_{k=1}^{t-1}\Delta Z_k^{d},
\qquad
\tilde{Z}_t^{w}=\tilde{Z}_1^{w}+\sum_{k=1}^{t-1}\Delta\tilde{Z}_k^{w},
$$

and subtracting the two equations gives

$$
e_t=e_1+\sum_{k=1}^{t-1}\big(\Delta Z_k^{d}-\Delta\tilde{Z}_k^{w}\big).
$$

Taking the squared norm on both sides and using $\|a+b\|^2\le 2\|a\|^2+2\|b\|^2$,

$$
\|e_t\|^2
\le 2\|e_1\|^2
+2\left\|\sum_{k=1}^{t-1}\big(\Delta Z_k^{d}-\Delta\tilde{Z}_k^{w}\big)\right\|^2 .
\qquad (10)
$$

Set $u_k=\Delta Z_k^{d}-\Delta\tilde{Z}_k^{w}$. To convert the overall trajectory deviation into a sum of local difference errors, the triangle inequality first gives

$$
\left\|\sum_{k=1}^{n}u_k\right\| \le \sum_{k=1}^{n}\|u_k\| .
\qquad (11)
$$

Writing the right-hand side as an inner product of the sequences $(1,1,\dots,1)$ and $(\|u_1\|,\|u_2\|,\dots,\|u_n\|)$ and applying the Cauchy–Schwarz inequality,

$$
\left(\sum_{k=1}^{n}1\cdot\|u_k\|\right)^2
\le
\left(\sum_{k=1}^{n}1^2\right)\left(\sum_{k=1}^{n}\|u_k\|^2\right).
\qquad (12)
$$

Combining (11) and (12),

$$
\left\|\sum_{k=1}^{n}u_k\right\|^2
\le
\left(\sum_{k=1}^{n}\|u_k\|\right)^2
\le
n\sum_{k=1}^{n}\|u_k\|^2 ,
$$

hence

$$
\left\|\sum_{k=1}^{n}u_k\right\|^2
\le
n\sum_{k=1}^{n}\|u_k\|^2 .
\qquad (13)
$$

Setting $n=t-1$ in (13) and substituting into (10) yields

$$
\|e_t\|^2
\le
2\|e_1\|^2
+2(t-1)\sum_{k=1}^{t-1}\big\|\Delta Z_k^{d}-\Delta\tilde{Z}_k^{w}\big\|^2 .
$$

Averaging over $t=1,\dots,T$ and absorbing the $T$-dependent coefficients into the constant $C_T$ gives

$$
\frac{1}{T}\sum_{t=1}^{T}\|e_t\|^2
\le
2\|e_1\|^2 + C_T\,\mathcal{L}_{\mathrm{trend}},
$$

that is,

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|Z_t^{d}-\tilde{Z}_t^{w}\big\|^2
\le
2\big\|Z_1^{d}-\tilde{Z}_1^{w}\big\|^2 + C_T\,\mathcal{L}_{\mathrm{trend}} .
$$

Lemma 1 follows. $\blacksquare$

---

## Appendix B — Proof of Lemma 2

Following the assumptions of the main text, let $r^t\in\mathbb{R}^{m}$ be the complete degradation representation at time $t$ in the shared latent space, with consecutive change $\Delta r^t=r^{t+1}-r^t$. The average approximation error of the deep branch is bounded:

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|\Delta^t-\Delta r^t\big\|^2 \le \varepsilon_d .
\qquad (1)
$$

The time–frequency branch has bounded representation error at the initial instant:

$$
\big\|\tilde{Z}_1^{w}-r^1\big\|^2 \le \varepsilon_w .
\qquad (2)
$$

The time–frequency deviation at time $t$ is $b_t=\tilde{Z}_t^{w}-r^t$. From the difference relation,

$$
b_t=b_1+\sum_{k=1}^{t-1}\big(\Delta\tilde{Z}_k^{w}-\Delta r^k\big).
$$

Adding and subtracting $\Delta Z_k^{d}$ inside the sum,

$$
b_t=b_1+\sum_{k=1}^{t-1}\Big[\big(\Delta\tilde{Z}_k^{w}-\Delta Z_k^{d}\big)+\big(\Delta Z_k^{d}-\Delta r^k\big)\Big].
$$

Set $u_k=\Delta\tilde{Z}_k^{w}-\Delta Z_k^{d}$ and $v_k=\Delta Z_k^{d}-\Delta r^k$, so that $b_t=b_1+\sum_{k=1}^{t-1}(u_k+v_k)$. By the squared-norm inequality and Cauchy–Schwarz,

$$
\begin{aligned}
\|b_t\|^2
&\le 2\|b_1\|^2 + 2\left\|\sum_{k=1}^{t-1}(u_k+v_k)\right\|^2 \\
&\le 2\|b_1\|^2 + 2(t-1)\sum_{k=1}^{t-1}\|u_k+v_k\|^2 \\
&\le 2\|b_1\|^2 + 4(t-1)\sum_{k=1}^{t-1}\big(\|u_k\|^2+\|v_k\|^2\big).
\end{aligned}
$$

Averaging over $t=1,\dots,T$ and absorbing the $T$-dependent coefficients into $C_T$,

$$
\frac{1}{T}\sum_{t=1}^{T}\|b_t\|^2
\le
2\|b_1\|^2
+2C_T\sum_{k=1}^{T-1}\big(\|u_k\|^2+\|v_k\|^2\big).
\qquad (10)
$$

Substituting $b_1=\tilde{Z}_1^{w}-r^1$, $u_k=\Delta\tilde{Z}_k^{w}-\Delta Z_k^{d}$, and $v_k=\Delta Z_k^{d}-\Delta r^k$ gives

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|\tilde{Z}_t^{w}-r^t\big\|^2
\le
2\big\|\tilde{Z}_1^{w}-r^1\big\|^2
+2C_T\sum_{k=1}^{T-1}\Big(
\big\|\Delta\tilde{Z}_k^{w}-\Delta Z_k^{d}\big\|^2
+
\big\|\Delta Z_k^{d}-\Delta r^k\big\|^2
\Big).
\qquad (11)
$$

Substituting (1), (2), and $\mathcal{L}_{\mathrm{trend}}=\frac{1}{T}\sum_{t=1}^{T}\|\Delta Z_t^{d}-\Delta\tilde{Z}_t^{w}\|^2$ into (11) yields

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|\tilde{Z}_t^{w}-r^t\big\|^2
\le
2\varepsilon_w + 2C_T\,\mathcal{L}_{\mathrm{trend}} + 2\varepsilon_d .
$$

Lemma 2 follows. $\blacksquare$

---

## Appendix C — Proof of Lemma 3

Assume that the BYOL projection mapping is **non-degenerate** on the data manifold of the current degradation features: there exists a positive constant $\kappa_{\mathrm{enh}}$ such that

$$
\frac{1}{T}\sum_{t=1}^{T}\big\|Z_t^{d}-\tilde{Z}_t^{w}\big\|^2
\;\le\;
\kappa_{\mathrm{enh}}\,\frac{1}{T}\sum_{t=1}^{T}\big\|\mu_t^{d}-\mu_t^{w}\big\|^2 .
$$

Combining this with the definition of the enhancement loss,

$$
\mathcal{L}_{\mathrm{enh}}=\frac{1}{T}\sum_{t=1}^{T}\big\|\mu_t^{d}-\mu_t^{w}\big\|^2 ,
\qquad\Longrightarrow\qquad
\frac{1}{T}\sum_{t=1}^{T}\big\|Z_t^{d}-\tilde{Z}_t^{w}\big\|^2
\le
\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}} .
$$

The assumption means that alignment in the shared projection space covers significant discrepancies between the two feature sets in the original latent space. Therefore, decreasing the BYOL projection loss constrains the discrepancy between the deep representation and the weighted time–frequency representation.

For any time $t$, insert $\tilde{Z}_t^{w}$ between $Z_t^{d}$ and $r^t$:

$$
Z_t^{d}-r^t=\big(Z_t^{d}-\tilde{Z}_t^{w}\big)+\big(\tilde{Z}_t^{w}-r^t\big).
$$

By the squared-norm inequality $\|a+b\|^2\le 2\|a\|^2+2\|b\|^2$,

$$
\|Z_t^{d}-r^t\|^2
\le
2\|Z_t^{d}-\tilde{Z}_t^{w}\|^2
+
2\|\tilde{Z}_t^{w}-r^t\|^2 ,
\qquad t=1,2,\dots,T .
$$

Averaging over $t=1,\dots,T$,

$$
\frac{1}{T}\sum_{t=1}^{T}\|Z_t^{d}-r^t\|^2
\le
\frac{2}{T}\sum_{t=1}^{T}\|Z_t^{d}-\tilde{Z}_t^{w}\|^2
+
\frac{2}{T}\sum_{t=1}^{T}\|\tilde{Z}_t^{w}-r^t\|^2 .
\qquad (3)
$$

Substituting Lemma 2, $\frac{1}{T}\sum_t\|\tilde{Z}_t^{w}-r^t\|^2\le 2\varepsilon_w+2C_T\mathcal{L}_{\mathrm{trend}}+2\varepsilon_d$, and the enhancement-loss bound into (3) gives

$$
\frac{1}{T}\sum_{t=1}^{T}\|Z_t^{d}-r^t\|^2
\le
2\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}}
+4\varepsilon_w
+4C_T\big(\mathcal{L}_{\mathrm{trend}}+\varepsilon_d\big).
$$

Lemma 3 follows. $\blacksquare$

---

## Appendix D — Proof of Theorem 1

Following the assumptions of the main text, let the final regression head $g:\mathbb{R}^{m}\to\mathbb{R}$ satisfy the $L$-Lipschitz condition

$$
|g(z_1)-g(z_2)|\le L\|z_1-z_2\|,
\qquad \forall z_1,z_2\in\mathbb{R}^{m}.
$$

The true remaining useful life satisfies $y^t=g^\ast(r^t)$, where $g^\ast$ is the ideal regression mapping, and the learned head has bounded approximation error w.r.t. $g^\ast$:

$$
\frac{1}{T}\sum_{t=1}^{T}\big(g(r^t)-g^\ast(r^t)\big)^2 \le \varepsilon_g .
\qquad (3)
$$

For any time $t$, the prediction error decomposes as

$$
\begin{aligned}
g(Z_t^{d})-y^t
&= g(Z_t^{d})-g^\ast(r^t) \\
&= \big[g(Z_t^{d})-g(r^t)\big] + \big[g(r^t)-g^\ast(r^t)\big].
\end{aligned}
$$

Squaring both sides and using $|a+b|^2\le 2|a|^2+2|b|^2$ gives

$$
|g(Z_t^{d})-y^t|^2
\le
2\,|g(Z_t^{d})-g(r^t)|^2
+
2\,|g(r^t)-g^\ast(r^t)|^2 .
\qquad (5)
$$

By Lipschitz continuity,

$$
|g(Z_t^{d})-g(r^t)|^2
\le
L^2\|Z_t^{d}-r^t\|^2 .
\qquad (6)
$$

Substituting (6) into (5), averaging over $t=1,\dots,T$, and combining with (3) yields the risk bound on the source training distribution:

$$
\mathcal{R}_S(g\circ f_d)
\le
2L^2\,\frac{1}{T}\sum_{t=1}^{T}\|Z_t^{d}-r^t\|^2
+
2\varepsilon_g .
$$

This risk bound is first established on the source training distribution. Since the feature-error bound holds for every degradation trajectory, the inequality is preserved after taking expectation over source samples.

By Lemma 3,

$$
\frac{1}{T}\sum_{t=1}^{T}\|Z_t^{d}-r^t\|^2
\le
2\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}}
+4\varepsilon_w
+4C_T\big(\mathcal{L}_{\mathrm{trend}}+\varepsilon_d\big),
$$

so that

$$
\mathcal{R}_S(g\circ f_d)
\le
4L^2\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}}
+8L^2\varepsilon_w
+8L^2C_T\big(\mathcal{L}_{\mathrm{trend}}+\varepsilon_d\big)
+2\varepsilon_g .
\qquad (8)
$$

Under the cross-domain condition, adopt the standard risk-decomposition relation from domain adaptation:

$$
\mathcal{R}_T(g\circ f_d)
\le
\mathcal{R}_S(g\circ f_d)
+
\lambda\,\mathrm{disc}(\mathcal{P}_S,\mathcal{P}_T) ,
\qquad (9)
$$

where $\lambda>0$ and $\mathrm{disc}(\mathcal{P}_S,\mathcal{P}_T)$ denotes the discrepancy between the source and target domains. Substituting (8) into (9) gives

$$
\mathcal{R}_T(g\circ f_d)
\le
4L^2\kappa_{\mathrm{enh}}\,\mathcal{L}_{\mathrm{enh}}
+8L^2\varepsilon_w
+8L^2C_T\big(\mathcal{L}_{\mathrm{trend}}+\varepsilon_d\big)
+2\varepsilon_g
+\lambda\,\mathrm{disc}(\mathcal{P}_S,\mathcal{P}_T) .
$$

Equivalently, after absorbing all coefficients into a single positive constant $C$ and writing the discrepancy term as $D(\mathcal{R}_S,\mathcal{R}_T)$,

$$
\mathcal{R}_T(g\circ f_d)
\le
C\Big(\mathcal{L}_{\mathrm{enh}}
+\mathcal{L}_{\mathrm{trend}}
+\varepsilon_d
+\varepsilon_w
+\varepsilon_g
+D(\mathcal{R}_S,\mathcal{R}_T)\Big).
$$

Theorem 1 follows. $\blacksquare$

---

*This document accompanies the ICASSP submission of BiTIDE. The complete derivations are also available in the project repository.*
