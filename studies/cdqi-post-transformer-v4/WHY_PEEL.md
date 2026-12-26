# Why CDQI bounds the residual and splits sequence memory

CDQI keeps individual bindings in an archive because a fixed recurrent state can lose them. The CPU study tests which entries the model can skip and whether low precision preserves the bounds on its activations.

## What the baselines show

Dense causal attention scans a growing key-value archive on each decode step. Position encoding shapes how it reads that archive. In the x86-64 reference run, the rotary position baseline falls from 76.39% at the training length to 13.89% at eight times that length. The linear position bias baseline falls from 84.72% to 36.11%.

The recurrent HouseholderDelta baseline compresses the past into a matrix. It reaches 90.28% with eight distinct keys at the training length and 29.17% at eight times that length, where as many as 32 distinct keys can occur and each head has rank at most 16. The benchmark changes both sequence length and the number of available keys.

All three baselines use a squared ReLU feed-forward map. Under an aligned input stress, their down projections exceed the conservative Q15.16 threshold of 32,767. The magnitude comes from multiplying two large terms before the projection.

## Why these mechanisms fail under the test

A softmax over past entries assigns all its probability to the archive, including when a query can be handled using only local or recurrent state. A beginning-of-sequence token can become an attention sink, an entry used to absorb extra probability. CDQI gives that probability a place to go by adding the recurrent output as an explicit candidate.

Time lag alone gives an overwritten key and an untouched key the same penalty when their ages agree. The two entries have different uses. The former may be stale, while the latter can still be the right answer. CDQI charges a write to an older entry when their keys are similar.

A fixed matrix can preserve a limited number of independent key-value bindings under linear readout. Compressing local state and individual bindings into that matrix gives both the same capacity limit. CDQI keeps a separate archive for the bindings.

Even a nonexpansive recurrent transition can accumulate large writes. With $\|k_t\|_2\le1$ and $0\le\beta_t\le2$, the homogeneous factor $I-\beta_t k_tk_t^\top$ has operator norm at most 1. Each step also adds an outer product, which can increase the state's norm.

## Three obstructions

### 1. Finite-rank recall and recurrent growth

For keys $k_i\in\mathbb R^{d_h}$ and a linear readout $Sk_i$, more than $d_h$ keys are linearly dependent. If $\sum_i a_i k_i=0$ for a nonzero vector $a$, exact retrieval requires $\sum_i a_i v_i=0$. Arbitrary values need not satisfy this identity. The same dependence creates indistinguishable histories for an additive outer-product summary, which maps values to $\sum_i v_i k_i^\top$.

When two histories $x,x'$ share a state $S(x)=S(x')$ but have targets $v\ne v'$, any readout $\widehat F$ from that state has a worst-case error at least half the target separation by the triangle inequality.

$$
\inf_{\widehat F}\max_{u\in\{x,x'\}}
\|\widehat F(S(u))-F(u)\|_\infty\ge\tfrac12\|v-v'\|_\infty.
$$

For the uncapped, undamped recurrence with $\beta_t=1$ and $v_t=e_1$, choose each unit key in the nullspace of the previous state. Then the state has one nonzero row and each write increases its squared norm by 1. Such a unit key exists at every step over the reals for $d_h>1$. The verifier constructs seven rational steps at $d_h=4$ with $\|S_t\|_F^2=t$, which crosses the proposed cap at step five.

The cap leaves $d_h$ orthogonal unit-key writes and overwrites exact when the write values have norm at most 1 and $\lambda=\beta=1$. The CPU model caps at chunk boundaries and projects every recurrent readout.

### 2. A static lag bias cannot meet both margins

Suppose the archive score is a bounded content term plus a nonincreasing static bias $b(t-j)$ with $b(1)=0$. If the old binding can gain at most $\Gamma$ from content over a recent distractor, recalling it at lag $T$ requires $b(T)>-\Gamma$.

For $M$ writes to the same key, the content score is the same across copies. Requiring a margin $\delta$ between each consecutive pair gives $b(T)\le-(M-1)\delta$, by summing those margins and using monotonicity. For $M>1+\Gamma/\delta$, the requirements conflict. The rational witness uses $\Gamma=16$, $\delta=4$ and $M=6$.

The overwrite rule adds a penalty only when a later key crosses the similarity threshold. With the witness parameters, an untouched key incurs zero penalty even at a lag of one million, and an identical unit-key overwrite incurs a penalty of $48(1/2)(1-1/2)^2=6$ before length scaling. The bounded tie-break still depends on lag.

### 3. A bounded input to a projection needs a bound where it is used

Squared ReLU and gated products grow quadratically under positive scaling in their active regimes. With fixed RMS normalisation gains, finite dimension and fixed weights, their amplitudes can still be large enough to exceed a finite hardware range. In the matched stress, a common post-normalisation input norm of $54.5\sqrt{64}=436$ produces baseline output peaks from 46,007.21 to 48,124.33.

Placing a compact-ball projection directly after the gated product gives each 64-wide group a norm ceiling of 16 before the down projection. It also gives a weight-dependent bound on each row. That bound can be checked once with rational arithmetic and applied to every input satisfying the group ceiling.

The output bound alone leaves the calculation exposed. An FP16 square can overflow before normalisation, making the reciprocal square root zero. Even the product of two finite operands can overflow. Dividing each operand by its own largest absolute component first bounds the product by one. The verifier carries the two scales through the denominator in FP32, as described in [SPEC.md](SPEC.md).

There is a related length-weighting question in training. If token gradients have equal second moment and zero pairwise cross terms, their sum has second moment proportional to the number of tokens. Dividing by the square root of that count gives equal second moment across lengths before shared normalisation. This optional objective is specified separately from the single-target recall experiment.

## How the pieces fit

The residual stays in a product of bounded balls because it blends the old state and a bounded branch output. The recurrent state has a norm cap and a bounded readout. Short causal delays let a mixer pair a token with its predecessor. The archive uses key similarity both to retrieve a binding and to decide whether a later write has made it stale.

Archive scores and the recurrent anchor scale with the same logarithmic length factor. A box and ball give an upper bound on each archive cluster's score. When that bound lies below the threshold, the sparse mixture drops the cluster and renormalises the remaining weights. On the synthetic null queries all clusters can be dropped, leaving the recurrent output.

## What the controls change

Grouping by key ID and overwrite status lets the screen use labels from the task. A rejected singleton counts as much as a rejected full cluster in the old metric. The new partition splits projected keys along their direction of greatest variance. It stops at five entries per leaf or fewer. Each skipped entry now counts once, and the verifier also reports the cluster fraction for comparison.

Plain W4 matches W4-H64 on the nine 45,958-parameter checkpoints from 32 to 1,024 tokens in [the paired test](README.md). The [ARM64 audit](https://github.com/Moissanite-Labs/holosphere/pull/31#issuecomment-8106133887) reported $\|u\|_2\approx11.8$. At width 64 the Hadamard rotation was unnecessary for recall.

If spikes exhaust FP16 range or leave too little INT4 resolution for the other components, spreading the spikes could help. Whether rotation helps in that regime remains open.

## When can skipping entries pay for routing?

The crossover uses a separate bandwidth estimate for one attention layer. Let $N$ count archived entries and $d=128$ be the aggregate key width, with the same width for values. Counting a multiply and add as two FLOPs, the query-key dots and weighted value sum cost $4dN$ FLOPs.

Reading both FP16 vectors costs $4dN$ bytes. At one FLOP per byte, a bandwidth limit of $B=300{,}000$ bytes per microsecond gives an effective rate of $B$ FLOPs per microsecond for this work.

Assume a skipped entry fraction $p=1/2$, bandwidth efficiency $\eta=17/20$ for surviving entries and $C=25$ microseconds for selection, metadata, reduction and launch. With no overlap, shared costs cancel. The dense and sparse times in microseconds are

$$
T_d=\frac{4dN}{B},\qquad T_s=C+\frac{4dN(1-p)}{B\eta}.
$$

The time saved per entry equals the time to transfer $4d[1-(1-p)/\eta]=512\cdot7/17$ bytes at dense bandwidth. A strict win requires

$$
N>\frac{CB}{4d[1-(1-p)/\eta]}
=\frac{25\cdot300{,}000\cdot17}{512\cdot7}
=\frac{3{,}984{,}375}{112},
\qquad N^*=\left\lfloor\frac{3{,}984{,}375}{112}\right\rfloor+1=35{,}575.
$$

`check_crossover` evaluates $T_d-T_s$ with rational arithmetic. It gives $-29/53125$ microseconds at 35,574 and $1/6375$ at 35,575. The threshold depends on the assumed bandwidth and overhead. The CPU verifier reads all keys to check the bounds, and exact pairwise overwrite scoring still costs $O(T^2d_h)$ per head in prefill. Device throughput and the cost of maintaining the partition remain unmeasured.
