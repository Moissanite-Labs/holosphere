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

The x86-64 reference run uses initialisation seed 20261226. The task asks for the most recently written value of a queried key. We trained each arm on sequences of length 32 at width 64 with four heads of width 16 and a vocabulary of 32 keys.

The five evaluation lengths used up to 8, 16, 24, 32 and 32 distinct keys per sequence, respectively. Each dense cell uses 72 synthetic examples from three batches. The sparse row uses the first 48 examples at each length.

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

### How many entries can the final query skip?

The original partition used key IDs and an overwrite flag. It could reject many small clusters while retaining most entries. The default now uses principal component analysis (PCA). It splits projected keys at the median along the direction of greatest variance until each leaf has at most five entries. The partition sees neither IDs nor overwrite labels.

We held the training stream fixed at seed 777 and varied the initialisation over seeds 20261227 through 20261234. Each run uses the same 48 queries per length for dense and sparse recall. Every partition uses the same FP64 score check, pivot rule and margin of 6.5. Each shuffled control randomly reassigns entries to the corresponding groups while keeping their sizes.

| Partition | Clusters skipped at 256 | Entries skipped at 256 | Clusters skipped at 512 | Entries skipped at 512 |
| --- | ---: | ---: | ---: | ---: |
| Time order, blocks of 16 | 0.04% | 0.04% | 0.06% | 0.06% |
| Key ID and overwrite flag, up to 16 | 76.55% | 52.34% | 65.74% | 46.77% |
| Shuffled ID groups | 41.50% | 13.69% | 29.07% | 4.75% |
| Shuffled PCA groups | 5.11% | 5.08% | 6.03% | 6.01% |
| PCA | 61.04% | 60.99% | 71.91% | 71.89% |

The table pools counts across eight seeds and four heads. Each query has one fewer archived entry than its length. PCA skipped more entries than the legacy partition on all eight seeds at both lengths. The verifier requires those paired wins and a mean entry skip above 55% at each length.

Sparse and dense recall must each reach 92% and differ by at most 2.5 percentage points across seeds. Both paths got 377/384 correct at 256 and 375/384 at 512.

Including the separate reference seed, all five partitions gave zero bound violations in 1,222,918 cluster checks. The CPU verifier reads every key to test each bound. Entry skip measures what the value mixture omits.

## Plain W4 and W4-H64

Both methods round weights in groups of 64 to integers from -7 to 7 with a shared scale. W4-H64 also rotates the group before quantisation and reverses the rotation afterwards. Each count uses the same 48 queries per checkpoint across nine checkpoints, including the reference run.

| Tokens | W4 correct out of 432 | W4-H64 correct out of 432 |
| ---: | ---: | ---: |
| 32 | 430 | 430 |
| 64 | 430 | 429 |
| 128 | 427 | 426 |
| 256 | 423 | 424 |
| 512 | 424 | 420 |
| 1,024 | 420 | 415 |

Plain W4 matches W4-H64 on these 45,958-parameter checkpoints from 32 to 1,024 tokens. Both must exceed 90% recall and stay within three percentage points of each other at each length. This is a practical tolerance for the test. It does not prove statistical equivalence.

At width 64 the audit reported a feed-forward input norm $\|u\|_2$ around 11.8. The peak across final queries in the nine local routing runs was 7.968. Recall did not require rotation. Spreading outliers may help when spikes exceed FP16 range or consume the available INT4 resolution. The paired test leaves that case open.

### Reference run and activation stress

W4-H64 rotates groups of 64 by a Walsh-Hadamard matrix, quantises to four bits and reconstructs the result on CPU. The recall test quantises eligible weights and uses no post-quantisation outlier repair (Peel2). The separate W4A4 down-projection stress quantises both weights and activations and reports signal-to-quantisation-noise ratio (SQNR).

| Model | 8x recall with W4-H64 | W4A4 stress SQNR | Feed-forward excess kurtosis |
| --- | ---: | ---: | ---: |
| Transformer with RoPE | 14.06% | 23.17 dB | 396.52 |
| Transformer with ALiBi | 35.94% | 22.10 dB | 99.19 |
| Pure HouseholderDelta | 31.25% | 21.97 dB | 168.23 |
| CDQI | 100.00% | 21.73 dB | 16.43 |

The W4-H64 accuracy uses 64 examples at length 256. In a separate injected-noise test, the RepDS shrinkage factor reduced the mean squared activation error by 10.44%. The rational suite checks its excess-risk identity in 64 cases.

## FP16 normalisation

At input norm 436, we aligned the input with each of the 128 up rows. Each product contains two blocks of 64. On the reference checkpoint naive FP16 failed on all 256 blocks, with 243 silent zeros and 13 NaNs. Scaling the gate and up vectors separately before multiplying them gave zero failures. The scales and reduction stay in FP32 until the output rounds to FP16.

At the specified ceiling of 16 we also tested the signed bisector of each gate and up row pair to stress their product. A failure means a nonfinite or entirely zero block where the reference is nonzero. The table reports the worst component error and worst relative block L2 error across nine checkpoints. The FP64 reference uses the FP32 projections before rounding either operand to half precision.

| Input norm | Blocks | Naive failures | Fixed failures | Max absolute error | Max relative L2 error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 436 | 2,304 | 2,304 | 0 | 0.0065602929979498015 | 0.0006685978702470199 |
| 16 | 4,608 | 1 | 0 | 0.0072159898725452365 | 0.0006891609374321154 |

At norm 16, six naive FP16 sums of squares overflowed. Computing the mean directly in half precision produced one failed output block. The scaled path kept every output finite and nonzero.

## Q15.16 projection headroom

Q15.16 stores signed values with 16 fractional bits. The verifier checks all 612 rows of each checkpoint, including the four write gate biases. It checks the original weights with rational arithmetic and separately bounds exact integer products after rounding the inputs, weights and biases. The worst integer bound was 30.896114, giving 1,060.55x headroom against the conservative limit of 32,767.

The aligned input at norm 436 gave down projection peaks of 48,004.38 with rotary positions, 46,007.21 with linear bias, 48,124.33 with the recurrent baseline and 6.57 with CDQI. These are CPU measurements. Device accumulator behaviour, throughput and the cost of maintaining the partition remain open.

The separate width 128 bandwidth estimate gives a first strict win at 35,575 entries. The verifier checks the two adjacent integer lengths using exact fractions.

## Reproduce

Use Python with the `torch` package installed. The verifier builds the synthetic data and trains the small models from seeded initialisations. It downloads no weights. Run these commands from this study directory.

```sh
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -B verify_cdqi_v4.py
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -O -B verify_cdqi_v4.py
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 python3 -I -B -W error verify_cdqi_v4.py
```

On x86-64 with Python 3.12.16 and `torch` 2.15.0, all three modes exited zero with identical stdout. The SHA-256 of stdout was `fc4ccac6190d765730428ddb2721d2da9d0d392a2a9d3fad6bd4410de57fcf8d`.

The [original ARM64 audit](https://github.com/Moissanite-Labs/holosphere/pull/31#issuecomment-8106133887) reported 49.38% of clusters skipped at 512, below the old 50% threshold. Dense recall of 69/72 (95.83%) cleared its 92% threshold.

Starting-weight changes of order `1e-7` moved the cluster fraction across the cutoff. Different FP32 reduction orders in BLAS can change training and which scores cross a threshold. That sensitivity does not identify a particular kernel.

On x86-64 the sensitivity test perturbed each initial linear weight uniformly in `[-1e-7, 1e-7]` with seed 42. Legacy cluster skip at 512 fell from 54.05% to 49.54%. PCA still skipped 60.49% of entries.

The new routing check uses paired entry counts and checks every bound. Hash parity applies within one software and CPU environment. The revised verifier still needs a native ARM64 run.

See [SPEC.md](SPEC.md) for operator definitions and [WHY_PEEL.md](WHY_PEEL.md) for the design rationale.
