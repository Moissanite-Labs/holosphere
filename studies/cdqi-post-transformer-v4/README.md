# Arch-Genesis v4 (CDQI)

Compact Dissipative Quotient-Innovation (CDQI) is a sequence model that combines a small running memory with an archive of past key-value pairs. It bounds the signals passed between layers and lowers the score of old entries when similar keys are written again. The CPU study verifies the bounds for the specified operators and checks how well the model recalls bindings beyond its training length.

## How it works

Split each layer input into blocks of 64. The compact-ball map $\Pi$ bounds each block's norm by $8g_{\max}=16$ for $g_{\max}=2$. The residual update blends two bounded states, so the bound holds at every depth.

$$
\Pi(x)_b=\frac{c^*g_b\odot x_b}{\sqrt{1+\|x_b\|_2^2/64}},
\qquad c^*=\frac{1}{1+\sigma_q^2/\sigma_s^2},
\qquad h^{(k)}=(1-\gamma_k)h^{(k-1)}+\gamma_k\Phi_k(h^{(k-1)}).
$$

A learned average over taps $\{0,1,2,4\}$ provides short-term context. The recurrent branch reads from the HouseholderDelta state before writing the current input. With $\lambda=63/64$, $\hat v_t=v_t/\sqrt{d_h}$ and $0<\beta_t<2$, the write and bounded readout are

$$
\tilde S_{t+1}=\lambda S_t(I-\beta_t k_tk_t^\top)+\beta_t\hat v_t k_t^\top,
\qquad y_t^{\mathrm{rec}}=\sqrt{d_h}\frac{S_tq_t}{\sqrt{1+\|S_tq_t\|_2^2}}.
$$

At each CPU chunk boundary the state becomes $S=\tilde S/\max(1,\|\tilde S\|_F/\sqrt{d_h})$. The archive uses Causal Self-Occlusion Tombstoning (CSOT) to charge an older entry for each later write whose key is sufficiently similar.

$$
o_j(t)=-\alpha_{\mathrm{occ}}\sum_{r=j+1}^{t-1}\frac{\beta_r}{2}
[(k_r^\top k_j-1/2)_+]^2,
\qquad \kappa(t)=\max\left(1,\frac{\log(e+t)}{\log(e+T_{\mathrm{ref}})}\right).
$$

The scores for the past entries and the recurrent anchor are $s_{t,j}=\kappa(t)(\gamma q_t^\top k_j+o_j(t))+b_{\mathrm{rmd}}(t-j)$ and $s_{t,0}=\kappa(t)\theta_0$. The bounded lag term $b_{\mathrm{rmd}}$ breaks ties. The weights and output are

$$
p_{t,j}=\frac{e^{s_{t,j}}}{\sum_{r=0}^{t-1}e^{s_{t,r}}},
\qquad y_t=p_{t,0}y_t^{\mathrm{rec}}+\sum_{j=1}^{t-1}p_{t,j}v_j.
$$

WD-CSD v6 screens archive clusters before mixing their values. Its upper bound uses the tighter bound from a ball and an axis-aligned box around the same midpoint. With cluster midpoint $m_c$, radius $R_c$ and box half-widths $h_c$, it skips clusters for which $U(q,c)<L^*(q)-\tau$, where $L^*$ is the larger of the recurrent anchor and a pivot cluster's exact maximum score.

$$
U(q,c)=\kappa(t)\gamma\big(q^\top m_c+\min(\|q\|_2 R_c,|q|^\top h_c)\big)
+\kappa(t)o_{\max}(c)+b_{\mathrm{rmd},\max}(c).
$$

## Recall beyond the training length

The task asks for the most recently written value of a queried key. We trained each arm on sequences of length 32 at width 64 with four heads of width 16 and a vocabulary of 32 keys. The five evaluation lengths used up to 8, 16, 24, 32 and 32 distinct keys per sequence, respectively. Each dense cell uses 72 synthetic examples from three batches.

| Model | Parameters | 1x / 32 | 2x / 64 | 4x / 128 | 8x / 256 | 16x / 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer with rotary position encoding (RoPE) | 45,312 | 76.39% | 23.61% | 16.67% | 13.89% | 11.11% |
| Transformer with linear position bias (ALiBi) | 45,312 | 84.72% | 75.00% | 38.89% | 36.11% | 34.72% |
| Pure HouseholderDelta | 45,572 | 90.28% | 55.56% | 36.11% | 29.17% | 22.22% |
| CDQI dense | 45,958 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| CDQI sparse with WD-CSD v6 | 45,958 | Unmeasured | Unmeasured | Unmeasured | 100.00% | 100.00% |
| CDQI with shuffled targets | 45,958 | Unmeasured | Unmeasured | Unmeasured | 4.17% | Unmeasured |

At initialisation, changing suffix tokens left prefix logits bit-identical in all four arms in the causal check. The shuffled-target control uses 96 examples. A separate one-layer token-stream test asks the model to use the previous occurrence of a token to predict its successor.

| One-layer induction model | 1x / 40 | 4x / 160 | 8x / 320 |
| --- | ---: | ---: | ---: |
| RoPE | 9.72% | 11.11% | 5.56% |
| CDQI delay taps | 100.00% | 100.00% | 100.00% |

## WD-CSD v6 pruning

The exact-rational trial set compares cluster upper bounds with individual scores in 256 cases. The pivot supplies a lower bound from its exact scores. The Markov null case represents a query that can use the recurrent output alone. The anisotropic case concentrates the key spread along one axis.

| Exact-rational regime | Clusters kept | Comparison clusters kept |
| --- | ---: | ---: |
| Isotropic | 12.50% | Unmeasured |
| Anisotropic, 20x | 12.50% | 80.39% with ball only |
| One-sided skew | 12.50% | Unmeasured |
| Partial cluster | 12.50% | Unmeasured |
| Markov null | 0.00% | 100.00% without the recurrent anchor and occlusion |

Across 256 of 256 trials there were zero bound violations. In the Markov null case, keeping zero clusters means the value gather can be bypassed. The CPU experiment reports that logical bypass. Hardware memory traffic remains to be measured.

| Trained model, final query | Sparse accuracy | Mean clusters pruned | Most-pruned head | Bound violations |
| --- | ---: | ---: | ---: | ---: |
| 8x / 256 | 100.00% | 68.23% | 91.75% | 0 |
| 16x / 512 | 100.00% | 54.05% | 86.55% | 0 |

Each sparse row uses two batches of 24 examples. The sparse path recomputes the probability weights over surviving entries and the recurrent anchor.

## W4-H64 quantisation

W4-H64 rotates groups of 64 by a Walsh-Hadamard matrix, quantises to four bits and reconstructs the result on CPU. The recall test quantises eligible weights and uses no post-quantisation outlier repair (Peel2). The separate W4A4 down-projection stress quantises both weights and activations and reports signal-to-quantisation-noise ratio (SQNR).

| Model | 8x recall with W4-H64 | W4A4 stress SQNR | Feed-forward excess kurtosis |
| --- | ---: | ---: | ---: |
| Transformer with RoPE | 14.06% | 23.17 dB | 396.52 |
| Transformer with ALiBi | 35.94% | 22.10 dB | 99.19 |
| Pure HouseholderDelta | 31.25% | 21.97 dB | 168.23 |
| CDQI | 100.00% | 21.73 dB | 16.43 |

The W4-H64 accuracy uses 64 examples at length 256. In a separate injected-noise test, the RepDS shrinkage factor reduced the mean squared activation error by 10.44%. The rational suite checks its excess-risk identity in 64 cases.

## Q15.16 projection headroom

Q15.16 is a signed fixed-point format with 16 fractional bits. The check uses 32,767 as a conservative magnitude limit. The aligned-input stress measures how large the down-projection output gets. Separately, each rational row certificate bounds a dot product over every input that meets the block ceiling, using $q_b^2\ge\|w_{r,b}\|_2^2$ and $q_b\ge0$.

$$
|(Wz)_r|\le 8g_{\max}\sum_b\|w_{r,b}\|_2\le 8g_{\max}\sum_b q_b.
$$

| Model | Measured down-projection peak | Under 32,767 | Certified rows | Worst row bound | Certified headroom |
| --- | ---: | --- | ---: | ---: | ---: |
| Transformer with RoPE | 48,004.38 | No | Unmeasured | Unmeasured | Unmeasured |
| Transformer with ALiBi | 46,007.21 | No | Unmeasured | Unmeasured | Unmeasured |
| Pure HouseholderDelta | 48,124.33 | No | Unmeasured | Unmeasured | Unmeasured |
| CDQI | 6.57 | Yes | 608 of 608 | 29.04 | 1,128.38x |

The headroom divides 32,767 by the unrounded maximum certificate bound. The certificate covers weight dot products under the input bound. Native Apple Neural Engine (ANE) accumulator behaviour and rounding require device tests.

## Law-4 scope

The study verifies a 45,958-parameter model on synthetic CPU tests. Long-context language modelling, native Metal and ANE execution, and wall-clock gains remain open. Exact CSOT still requires $O(T^2d_h)$ work per head in dense prefill. The next planned scaling test takes CDQI to one million parameters on GPU.

## Reproduce

Use Python with PyTorch already installed. The verifier builds the synthetic data and trains the small models from seeded initialisations. It downloads no weights. Run these commands from this study directory.

```sh
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -B verify_cdqi_v4.py
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -O -B verify_cdqi_v4.py
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -B -W error verify_cdqi_v4.py
```

The three modes produced identical output on x86-64 with Python 3.12.16 and PyTorch 2.15.0. The canonical result payload has SHA-256 digest `164a72f10b2c4d51b943629746dc0db9d39ab4808a0510ed592f361501c828cb`.

See [SPEC.md](SPEC.md) for operator definitions and [WHY_PEEL.md](WHY_PEEL.md) for the design rationale.
