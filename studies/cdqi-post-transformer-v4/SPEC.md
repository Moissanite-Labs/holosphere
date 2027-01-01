# Compact Dissipative Quotient-Innovation (CDQI) v4 specification

CDQI routes sequence memory through a bounded recurrent state and an archive of past key-value pairs. The recurrent path handles queries that need no archive match. The archive keeps individual bindings available even when their number exceeds the recurrent state's rank. Both paths feed the same bounded residual stream.

## 1. Compact-ball normalisation and noise shrinkage

Split an input into contiguous blocks $x_b \in \mathbb{R}^{64}$. The 64-wide groups also match the orthogonal Walsh-Hadamard matrix $H_{64}\in\{\pm 1/8\}^{64\times64}$. Set $g_i = g_{\max}\tanh(\tilde{\gamma}_i)$, $g_{\max}=2$, with initial gain $\sqrt{2}$ obtained from $\tilde{\gamma}_i(0)=\operatorname{arctanh}(\sqrt{2}/g_{\max})$.

$$
\Pi_{\mathcal B,64}(x;g,\sigma_q)_b =
c^*(\sigma_q)g_b\odot\frac{x_b}{\sqrt{1+\|x_b\|_2^2/64}},
\qquad c^*(\sigma_q)=\frac{1}{1+\sigma_q^2/\sigma_s^2}.
$$

Each block satisfies $\|\Pi_{\mathcal B,64}(x)_b\|_2 < 8g_{\max}=16$, which also bounds the largest component. The Jacobian singular values of $u/\sqrt{1+\|u\|_2^2/64}$ lie in $(0,1]$. Multiplication by the gains and $c^*\in(0,1]$ leaves the full map globally $g_{\max}$-Lipschitz.

Let $A_s=\sigma_s^2>0$ be signal variance and $B_q=\sigma_q^2$ be uncorrelated noise variance. For a scale factor $1/(1+a)$, the mean squared error $R(a)=(A_sa^2+B_q)/(1+a)^2$ is minimised by $a_*=B_q/A_s$. This is the RepDS shrinkage rule used in the verifier.

$$
R(a)-R(a_*)=\frac{A_s(a-a_*)^2}{(1+a)^2(1+a_*)}\ge0.
$$

## 2. Dissipative residual flow

Let $\mathcal K_R=\{h:\|h_b\|_2\le R\ \forall b\}$, where $R=8g_{\max}$. Project the token embeddings into this set. Each mixer or feed-forward sublayer outputs $\Phi_k(h)\in\mathcal K_R$, then updates the residual by interpolation:

$$
h^{(k)}=(1-\gamma_k)h^{(k-1)}+\gamma_k\Phi_k(h^{(k-1)}),
\qquad 0<\gamma_k<1.
$$

The set is convex, so the same $R$ bounds every residual block at any depth. The distance measure $V(h)=\max_b(\|h_b\|_2-R)_+$ satisfies $V(h^{(k)})\le(1-\gamma_k)V(h^{(k-1)})$. For finitely many layers, $-\min_k\gamma_k$ bounds the log contraction since $\log(1-\gamma_k)\le-\gamma_k$.

The direct identity path in the Jacobian has coefficient $\prod_{k=1}^{2L}(1-\gamma_k)$. A finite-depth certificate checks this product against a positive floor. With $\gamma_k=1/(2L)$ it tends to $e^{-1}$. This coefficient describes the identity path and leaves the full Jacobian dependent on the sublayers.

## 3. Causal delay taps

For each head $h$ and projection $r\in\{q,k,v\}$, mix four delayed inputs using nonnegative weights that sum to 1. Let $u_t=\Pi_{\mathcal B,64}(h_t)$ and $u_s=0$ before the sequence starts.

$$
\tilde r_{t,h}=\sum_{\ell\in\{0,1,2,4\}}\mu_\ell^{(r,h)}W_r^{(h)}u_{t-\ell},
\qquad \mu^{(r,h)}=\operatorname{softmax}(\tilde\mu^{(r,h)}).
$$

The tap mixture has Lipschitz constant at most 1 in the maximum norm over its already projected inputs. In the limiting one-hot setting, the key uses tap 1 and the query and value use tap 0. This pairs the previous token with the current value in one layer. The benchmark trains soft tap weights.

Use $\epsilon_0=1/8$ to bound queries and keys by 1, and bound each value by $\sqrt{d_h}$:

$$
q_{t,h}=\frac{\tilde q_{t,h}}{\sqrt{\epsilon_0^2+\|\tilde q_{t,h}\|_2^2}},
\qquad
k_{t,h}=\frac{\tilde k_{t,h}}{\sqrt{\epsilon_0^2+\|\tilde k_{t,h}\|_2^2}},
\qquad
v_{t,h}=\frac{\tilde v_{t,h}}{\sqrt{1+\|\tilde v_{t,h}\|_2^2/d_h}}.
$$

## 4. HouseholderDelta state and chunked readout

Suppress the head index and let $R_S=\sqrt{d_h}$, $\hat v_t=v_t/R_S$, $\lambda=63/64$ and $\beta_t=2\sigma(w_\beta^\top u_t+b_\beta)$. Read from the state before the current write and map the readout into a ball of radius $R_S$:

$$
y_t^{\mathrm{rec}}=R_S\frac{S_t q_t}{\sqrt{1+\|S_t q_t\|_2^2}},
\qquad
\tilde S_{t+1}=\lambda S_t(I-\beta_t k_t k_t^\top)+\beta_t\hat v_t k_t^\top.
$$

For a cap applied at a state boundary, use

$$
S_{t+1}=\frac{\tilde S_{t+1}}{\max(1,\|\tilde S_{t+1}\|_F/R_S)}.
$$

At each capped boundary, $\|S\|_2\le\|S\|_F\le R_S$. For $m\le d_h$ orthogonal unit keys, unit-bounded write values and $\lambda=\beta=1$, each write replaces just one column in the key basis. Then $\|S\|_F^2\le m$, so the cap leaves those writes and overwrites exact.

The CPU model applies the cap at the end of each chunk of up to 16 steps. Inside a chunk, use zero-based indices $a,b$ with initial state $S_0$. Define $M_{ab}=\beta_a\lambda^{a-b} k_a^\top k_b$ for $a>b$, and zero otherwise. Solve the unit lower triangular system for updates $U_a$:

$$
[(I+M)U]_a=\beta_a(\hat v_a-\lambda^{a+1}S_0 k_a).
$$

$$
S_a q_a=\lambda^a S_0 q_a+\sum_{b<a}\lambda^{a-1-b}(q_a^\top k_b)U_b.
$$

The verifier compares the uncapped chunked WY solve with uncapped sequential writes. The maximum FP32 difference is $2.98\times10^{-7}$. The capped boundary may alter the next chunk's starting state. The readout bound still holds for every step because the readout has its own projection.

## 5. Archive scores, recurrent anchor and sparse screening

### Overwrite penalty

For a strictly past entry $j<t$, Causal Self-Occlusion Tombstoning (CSOT) lowers its score when later writes have similar keys.

$$
o_j(t)=-\alpha_{\mathrm{occ}}\sum_{r=j+1}^{t-1}\frac{\beta_r}{2}
\left[(k_r^\top k_j-1/2)_+\right]^2\le0.
$$

If every later key has dot product at most $1/2$ with $k_j$, the penalty stays zero regardless of elapsed time. For identical unit keys, $\alpha_{\mathrm{occ}}=48$ and $\beta_r=1$, a single overwrite adds $-6$ to the logit before length scaling. Learned weights and keys can produce other penalties.

### Length scaling and recurrent mixture

Let $T_{\mathrm{ref}}=32$ for the direct recall model. The optional bounded tie-break term $b_{\mathrm{rmd}}$ uses lag $\Delta=t-j$.

$$
\kappa(t)=\max\left(1,\frac{\log(e+t)}{\log(e+T_{\mathrm{ref}})}\right),
\qquad
b_{\mathrm{rmd}}(\Delta)=-\frac{\alpha_{\mathrm{rmd}}}{6}
\sum_{m=0}^5\frac{\Delta}{\Delta+4^m},
\quad 0\le\alpha_{\mathrm{rmd}}\le2.
$$

$$
s_{t,j}=\kappa(t)(\gamma q_t^\top k_j+o_j(t))+b_{\mathrm{rmd}}(t-j),
\qquad s_{t,0}=\kappa(t)\theta_0.
$$

The scale multiplies both the archive content and overwrite term and the recurrent anchor. It preserves the sign of their difference before the tie-break. A positive scaled margin can overcome the bounded tie-break. Controlling softmax mass across many distractors also requires a sufficient margin relative to their number.

$$
p_{t,j}=\frac{e^{s_{t,j}}}{\sum_{r=0}^{t-1}e^{s_{t,r}}},
\quad 0\le j<t,
\qquad
y_t=p_{t,0}y_t^{\mathrm{rec}}+\sum_{j=1}^{t-1}p_{t,j}v_j.
$$

The weights sum to 1. All values and the recurrent readout are bounded by $\sqrt{d_h}$, so their mixture is also bounded by $\sqrt{d_h}$.

### WD-CSD v6 cluster bounds

The default partition uses only the projected keys for one head. Centre the keys in each node, project them onto the leading eigenvector of their scatter matrix and split at the median. Fix the sign by making the largest absolute coordinate positive and use a stable sort for ties. Stop at five entries or fewer. Overwrite penalties enter the score after grouping.

Cover each cluster $c$ by an axis-aligned box with midpoint $m_c$ and half widths $h_c$, and a ball around the same midpoint with radius $R_{\mathrm{mid},c}$. The box uses directed rounding for its int8 endpoints and a scale $s_c$ with $127s_c\ge\mathrm{amax}_c$, the largest key component magnitude in the cluster. For $\gamma\ge0$, either enclosure gives an upper score bound:

$$
U(q,c)=\kappa(t)\gamma\Big[q^\top m_c+
\min\big(\|q\|_2R_{\mathrm{mid},c},|q|^\top h_c\big)\Big]
+\kappa(t)o_{\max}(c)+b_{\mathrm{rmd},\max}(c).
$$

The midpoint scores select a pivot cluster. Its exact maximum score and the recurrent anchor give a lower bound on the overall best score:

$$
c^*=\arg\max_c\big(\kappa(t)\gamma q^\top m_c+\kappa(t)o_{\max}(c)+
b_{\mathrm{rmd},\max}(c)\big),
\qquad L^*(q)=\max\big(s_{t,0},\max_{j\in c^*}s_{t,j}\big).
$$

Skip clusters with $U(q,c)<L^*(q)-\tau_{\mathrm{prune}}$. The CPU model uses $\tau_{\mathrm{prune}}=6.5$ and recomputes softmax over the retained entries and recurrent anchor. If all upper bounds lie below the recurrent threshold, the retained value set is empty and the output is $y_t^{\mathrm{rec}}$. The exact bound protects the score threshold. Dense softmax can still assign mass to discarded entries.

A packed layout at head width 128 uses 264 bytes per cluster for int8 endpoints and scale and radius metadata, with overwrite and tie-break maxima tracked separately. The CPU verifier uses head width 16 and also reads raw keys and values when it constructs and checks clusters.

## 6. Feed-forward projection and loss

Put a compact-ball map between the SiLU-gated product and the down projection. Apply the same map to bound the branch before it rejoins the residual.

$$
u_2=\Pi_{\mathcal B,64}(h),\qquad
z=\Pi_{\mathcal B,64}(\operatorname{SiLU}(W_{\mathrm{gate}}u_2)\odot W_{\mathrm{up}}u_2),
\qquad
\Phi_{\mathrm{ffn}}(h)=\Pi_{\mathcal B,64}(W_{\mathrm{down}}z).
$$

For FP16 inputs, let $a,b$ be the separate block maxima of the absolute SiLU gate and up vectors. Replace a zero maximum with one. In FP32 form $v=(\mathrm{gate}/a)\odot(\mathrm{up}/b)$ and $s=ab$. Evaluate the normalised product as

$$
\frac{s v}{\sqrt{1+s^2\|v\|_2^2/64}}.
$$

Every component of $v$ has magnitude at most one. For finite half inputs, $s^2\le 65504^4$, within FP32 range. Apply the gain and shrinkage before rounding back to FP16. This protects the product and reduction, assuming the individual operands are already finite.

For row $r$ of a projection with weights $w_{r,b}$ split into blocks, the triangle and Cauchy-Schwarz inequalities give

$$
|(Wz)_r|\le 8g_{\max}\sum_b\|w_{r,b}\|_2.
$$

For a mixed-length objective, an optional square-root token weighting is

$$
\mathcal L=\frac{\sum_b n_b^{-1/2}\sum_{t=1}^{n_b}\ell_{b,t}}{\sum_b\sqrt{n_b}}.
$$

If token gradients have equal second moment and zero pairwise cross terms, the numerator's per-task gradient has second moment independent of $n_b$. The common denominator scales all tasks together. The direct recall verifier trains with one target per sequence.

## 7. Rational certificates

The inference step constructs candidate witnesses. The checker uses integers and rational numbers and rejects any Python float nested in a certificate. It verifies the witness without searching for one.

| Certificate | Conditions checked |
| --- | --- |
| Linear row | $q_b\ge0$, $q_b^2\ge\|w_{r,b}\|_2^2$, and $\lvert b_r\rvert+8g_{\max}\sum_b q_b\le32{,}767$ |
| Residual flow | Rates $\gamma_k\in(0,1)$ and identity path coefficient above a positive floor |
| State and taps | $\mu_\ell\ge0$, $\sum_\ell\mu_\ell=1$, $\beta\in[0,2]$, $R_S^2=d_h$ |
| Cluster bounds | Directed scale, containment, nonpositive overwrite penalty, and valid pivot and box/ball bounds |
| Shrinkage | $0<c^*\le1$ and $c^*=(1+B_q/A_s)^{-1}$ |

The verifier checks all 612 linear rows per checkpoint, including the four biases in the write gate. It also rounds each weight and bias to the nearest Q15.16 integer, with ties to even.

Let $S=2^{16}$, $W_b$ be the integer weight blocks and $B$ the integer bias. Rounding a real input block of norm at most 16 increases its scaled norm by at most $\sqrt{64}/2=4$. Cauchy-Schwarz therefore bounds the absolute integer sum, including any partial sum, by

$$
S|B|+(16S+4)\sum_b\left\lceil\sqrt{\sum_i W_{b,i}^2}\right\rceil\le 32767 S^2.
$$

The verifier checks the last inequality with integers for each row. It assumes exact products and accumulation before rescaling. Intermediate rounding or saturation in a device kernel requires its own test. [README.md](README.md) reports the measured results.
