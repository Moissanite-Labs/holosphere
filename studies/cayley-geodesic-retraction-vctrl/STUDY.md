# Exact Cayley steps for orthogonal control frames

Run `./check.sh` on Linux with GCC, Python 3 and Lean 4.36.0. It regenerates
the certificate in a temporary directory, compares all three isolated Python
modes with optimized and sanitized C11, benchmarks the C retraction, builds
the proofs and replays them with `leanchecker --fresh`. It checks every
theorem's axiom report and enforces a 200 MiB replay budget.

## Algebra

Write the step as $Y=(sI-W)(sI+W)^{-1}=C/D$ for integer skew $W$ and $s>0$.
For the cross-product matrix of $(a,b,c)$,

$$D=s^2+a^2+b^2+c^2,\qquad C=DI+2W^2-2sW.$$

Lean proves $\det(sI+W)=sD>0$, the cleared inverse equation, both Gram
identities, $\det C=D^3$ and invariance of the axis. For the four-dimensional
upper triangle $(a,b,c,d,e,f)$ in row order, let $S$ be its squared length,
$P=af-be+cd$, and let $V$ have upper triangle $(f,-e,d,c,-b,a)$. Then

$$D=s^4+s^2S+P^2,\qquad C=(D-2P^2)I+2s^2W^2-2s(s^2W+PV).$$

The four-dimensional Lean proofs use $s=1$. They establish $\det(I+W)=D\ge1$
and $(I+W)C=D(I-W)$. Replacing $P$ by any integer $p$ in both formulas
gives $C^TC=(D^2-4(p-P)^2)I$. Thus the true Pfaffian gives exact
orthogonality. Orientation follows since $I-W=(I+W)^T$ has the same
determinant. Both executable verifiers also check scaled four-dimensional
examples and compute $\det C$ directly. Any subset of the orthogonal
columns forms a Stiefel frame.

The Lean file builds integer ring laws from natural differences and proves
a sparse polynomial evaluator sound. Kernel reduction compares normal
forms. The finite-sum proofs work in arbitrary dimension. For $E=I-2W$,
$E^TE-I=4W^TW$, so its squared Frobenius defect is $16\|W^TW\|_F^2$.
A nonzero entry makes a diagonal Gram entry positive. Right multiplication
by $I+tW$ clears the denominator in

$$Y(tW)-(I-2tW)=2t^2W^2(I+tW)^{-1}.$$

This proves first-order tangent agreement. The Cayley step need not equal
the exponential map at finite step size.

## Quantization and paths

For $Q=q/B$ round each entry of $BY$ to nearest with ties to even.
Then $|Q-Y|\le1/(2B)$ entrywise. Using $|Y_{ij}|\le1$ in the two cross
terms and the quadratic error bounds each Gram entry's change by
$n(4B+1)/(4B^2)$. The cleared Lean theorem `quantizedDefect` uses
$|C_{ij}|\le D$ and $|2(Dq_{ij}-BC_{ij})|\le D$ to prove the single-step bound

$$\|Q^TQ-I\|_F^2\le\epsilon_n(B)=\frac{n^4(4B+1)^2}{16B^4}.$$

Each path starts at the identity and left-multiplies 64 steps. The scale
cycles through 4, 6, 5, 7, 4, 5, 6, 5. Every eight steps the active plane
cycles through 01, 02 and 03 in four dimensions, or 01, 02 and 12 in
three. The upper entry switches from +1 to −1 halfway through. In four
dimensions the complementary plane has the same sign except for plane 02.
Only individual Cayley steps are rounded. Products are exact.

| Dimension | Update | Final first-column squared norm | Final squared Gram defect |
|---|---|---:|---:|
| 3 | Exact | 1 | 0 |
| 3 | Euclidean | 1175.181 | 1688763.940 |
| 3 | Grid 16 | 0.893512 | 0.027411 |
| 3 | Grid 64 | 0.983588 | 0.000644 |
| 3 | Grid 256 | 0.926705 | 0.012933 |
| 4 | Exact | 1 | 0 |
| 4 | Euclidean | 12656.398 | 640636369.648 |
| 4 | Grid 16 | 0.860526 | 0.077810 |
| 4 | Grid 64 | 0.978178 | 0.001904 |
| 4 | Grid 256 | 0.903464 | 0.037276 |

At each prefix the Euclidean squared norm exceeds 501/500 times its
previous value and the squared defect exceeds 21/20 times its previous
value. Every rounded prefix has squared norm between 1/2 and 3/2 and
squared defect below 1. These are trajectory-specific checks. The
single-step bound improves with resolution, while rounding errors can
accumulate differently across grids.

## Replay format and negative control

`certificate.json` stores canonical integer arrays. Each probe lists
dimension, scale, upper triangle, denominator, row-major numerator and
the squared drift numerator over $s^4$. Steps insert a zero-based tick
after the dimension, then append three grid arrays and five path arrays.
Grid arrays contain $B$, flattened $q$, the squared defect numerator over
$B^4$ and the two integers of $\epsilon_n(B)$. For a cumulative product
$M/r$, path arrays store $r$, $(M^TM)_{00}-r^2$ and
$\|M^TM-r^2I\|_F^2$ in exact, Euclidean and increasing grid order.
Stdout truncates ratios to millionths. Run
`python3 -I -B python/verify_cayley_retraction.py --write` here to regenerate.

Python uses the closed forms. C expands cofactors and uses checked
128-bit arithmetic with base-$10^9$ limbs for long products. Both pin the
input schedule and independently replay ten mutations at twelve verified
prefixes, changing scale, skew, denominator, numerator, drift, quantized
entry, local error, bound, exact defect or Euclidean norm.

The last probe uses $2^{27}(1,1,1,1,0,-1)$. A naive cofactor inverse with
left-to-right expansion loses the low-order determinant terms. Volatile
binary64 operations in C and rational simulation of each rounding in
Python give squared defect about 11.654321. The exact result has zero
defect. This failure concerns the specified evaluation order and inverse
algorithm. It does not imply that every binary64 solver fails on this input.
