# Why a rotation carries a phase

The certificate has two kinds of exact result. Polynomial identities hold
for arbitrary rational inputs by interpolation. Finite enumerations cover
every ordered group product and every corner of a spherical Voronoi cell.
The [replayable output](certificates/holonomy.json) records the counts,
worst-case witnesses and scopes. The floating-point kernels have a separate
bitwise parity test.

## Why the three-sphere?

Write $q=w+xi+yj+zk$ with $ij=k$ and $i^2=j^2=k^2=-1$. The matrix

$$
  \begin{pmatrix} w+ix & y+iz \\ -y+iz & w-ix \end{pmatrix}
$$

respects multiplication and has determinant $N(q)=w^2+x^2+y^2+z^2$.
The unit condition gives exactly $SU(2)$. Left translation carries the
tangent basis $i,j,k$ to the global frame $qi,qj,qk$. This proves
parallelizability and provides a coordinate-free way to carry directions.

A multiplication with identity on a positive-dimensional sphere is already
restrictive. Its Hopf construction has Hopf invariant one, so Adams's theorem
leaves dimensions 1, 3 and 7. The unit octonions in dimension 7 have a
nonassociative multiplication. To rule out *any* Lie group structure there,
use compactness. A compact connected group with simply connected underlying
sphere of dimension greater than one has semisimple Lie algebra, since its
universal cover cannot have a Euclidean factor. Each compact simple factor
contributes a nonzero degree-three real cohomology class, represented by
the invariant form $\langle X,[Y,Z]\rangle$ for an invariant metric.
But $H^3(S^7;\mathbb R)=0$. The remaining spheres are the two-element
group $S^0$, the circle $S^1$ and the unit quaternions $S^3$. Only the last
is nonabelian. Parallelizability alone would also allow $S^7$.

## Why compute with integer numerators?

For integers $(s,x,y,z)$ put $r=x^2+y^2+z^2$. The identity
$(s^2-r)^2+4s^2r=(s^2+r)^2$ puts

$$
  q=\frac{(s^2-r,2sx,2sy,2sz)}{s^2+r}
$$

on the unit sphere unless all parameters vanish. The inverse slope is
$\operatorname{Im}(q)/(1+w)$ away from $-1$, which is obtained with $s=0$.
Clearing denominators covers every rational point. There is no repeated
floating-point normalization.

Conjugation $v\mapsto qv\bar q$ on imaginary quaternions gives the
Euler–Rodrigues matrix $R(q)$. Associativity gives the composition law.
The homogeneous formulas satisfy

$$
R(pq)=R(p)R(q),\quad R(q)^T R(q)=N(q)^2 I,\quad
\det R(q)=N(q)^3,\quad R(-q)=R(q).
$$

The kernel on unit quaternions is $\{1,-1\}$ because only scalars commute
with all three axes. A real rotation about $u$ by $\theta$ lifts to
$\pm(\cos(\theta/2)+u\sin(\theta/2))$. Thus the real map is a double
cover. Over the rationals the two lifts exist for every rotation **in
the image**. A quarter-turn about $i$ has rational matrix entries and
irrational unit lifts. Allowing any rational nonzero numerator and dividing
$R(q)$ by $N(q)$ also represents that quarter-turn.

### Why do finite grids suffice?

A homogeneous polynomial of degree $d>0$ in four variables is determined by
the nonnegative integer tuples whose entries sum to $d$. On that affine
hyperplane eliminate the fourth coordinate. Products of binomial polynomials
$\prod_{j=1}^3 \binom{x_j}{a_j}$ with $\sum a_j\le d$ form a triangular
evaluation matrix with diagonal one on the remaining grid. Vanishing there
implies vanishing on the hyperplane, and homogeneity extends this to a
dense set. The same grid handles lower homogeneous degrees.

The associator is trilinear, so 64 basis triples suffice. Norm composition
and matrix composition are biquadratic, giving $10^2$ pairs. Fiber invariance
uses $10\cdot3$ pairs. The chart identity uses 35 quartic nodes and the
determinant 84 sextic nodes. The additional 224 rational points and 16
phases exercise the fraction representation. These counts have different
roles and are not estimates of statistical confidence.

## Why does direction leave a circle?

The first column of $R(q)$ is the Hopf map $h(q)=qi\bar q$. Two lifts
of the same direction differ by right multiplication by a unit commuting
with $i$, exactly the circle $c+is$. In particular taking
$(c,s)=(u^2-v^2,2uv)/(u^2+v^2)$ leaves $h$ unchanged. Before division the
identity is $h(q(c+is))=(c^2+s^2)h(q)$. A physical rotation about the
chosen direction advances by twice the fiber angle. The two lifts $q,-q$
represent the same frame in $SO(3)$.

This description is local in the base. A continuous global phase origin
would give a product $S^2\times S^1$ with nontrivial fundamental group,
whereas $S^3$ is simply connected. Quaternion coordinates avoid the
singular Jacobian of an Euler chart. Choosing one phase over every
direction would reintroduce a singularity.

### Why half the solid angle?

Take the connection $A=\langle\bar q\,dq,i\rangle$. Horizontal transport
has $A=0$. At the identity $dA(j,k)=-2$ by the Lie bracket. The derivative
of $h$ sends $j,k$ to $-2k,2j$, giving oriented area 4. Invariance therefore
gives $dA=-h^*\omega/2$ for unit-sphere area form $\omega$. The horizontal
phase change is minus the integral of this curvature, namely $+\Omega/2$
modulo $2\pi$ with this orientation.

The executable check works directly on edges. Regard $a,b,c$ as pure unit
quaternions. Along the short arc from $a$ to $b$ the left rotor has numerator
$1-ba=(1+a\cdot b,a\times b)$. Its squared norm is $2(1+a\cdot b)$.
The axis is perpendicular to the whole arc, so the lift is horizontal.
The ordered product is

$$
(1-ac)(1-cb)(1-ba)=2(D+Ta),\quad
D=1+a\cdot b+b\cdot c+c\cdot a,\quad T=a\cdot(b\times c).
$$

Conjugating by the initial lift sends $a$ back to $i$. The program
compares both signed components with the solid-angle formula
$\Omega=2\operatorname{atan2}(T,D)$, including $D<0$, without evaluating
a transcendental function. It checks each intermediate projection and
rejects antipodal edges and degenerate triangles.

* For $i\to j\to k\to i$, $D=T=1$. The area is $\pi/2$ and the final lift
  starting at 1 is $(1+i)/\sqrt2=e^{i\pi/4}$. Its primitive numerator
  and squared length are exact integers. Rational normalization here is
  impossible. Reversing the loop conjugates the phase.
* Replacing $k$ by $(0,7/25,24/25)$ gives $D=32/25$, $T=24/25$ and the
  rational phase $(4+3i)/5$. For a general starting point the formula is
  $q_{\rm final}=q_{\rm init}e^{i\Omega/2}$, with the phase on the right.

## Why use finite subgroups?

The commutator $iji^{-1}j^{-1}=-1$ retains a central sign that disappears
in $SO(3)$. Every homomorphism into an abelian phase group kills it. The
two half turns commute downstairs, while rotations about unequal axes at
general angles need not commute even downstairs. A single additive angle
cannot preserve path composition. Euler coordinates have a separate chart
singularity. Neither observation supplies a numerical drift rate.

The binary tetrahedral, octahedral and icosahedral subgroups $2T,2O,2I$
lift the rotational symmetry groups of the Platonic solids and have orders
24, 48 and 120. The exceptional McKay graphs obtained by tensoring irreducible
representations with the defining two-dimensional representation are affine
$E_6,E_7,E_8$, respectively. The cyclic and binary dihedral families give
the affine $A$ and $D$ series. This classification explains the available
exceptional symmetries. The executable certificates cover $2T$ and $2I$.

Generate the eight signed axes and sixteen half-units. For $2I$ add the
96 even permutations of $(0,\pm1,\pm1/\varphi,\pm\varphi)/2$, with
$\varphi=(1+\sqrt5)/2$. Integer pairs at denominator four suffice.
Order comparisons of opposite-signed coefficients in $a+b\sqrt5$ reduce
to comparing $a^2$ with $5b^2$. Each left action is checked as a permutation.
Per-site dot multiplicities, including self, are

| Sites | $+1,-1$ each | $+1/2,-1/2$ each | Zero | $\pm\varphi/2$ each | $\pm1/(2\varphi)$ each |
|---|---:|---:|---:|---:|---:|
| 24 | 1 | 8 | 6 | 0 | 0 |
| 120 | 1 | 20 | 30 | 12 | 12 |

For a unit query, nearest means maximum dot. Antipodal pairs also allow
maximum absolute dot for rotations modulo sign. The exact implementation
generates sites from coordinates without an angle or product lookup table.
The native kernel materializes a small generated array once per batch suite.
Off ties, nearest-site selection is equivariant under group translation.
On ties the set of winners transforms equivariantly and choosing the first
index can break that symmetry. A finite alphabet cannot preserve every
continuous rotation.

### What is the worst possible query?

Let $\cos\rho=\min_{\|x\|=1}\max_{p\in C}\langle x,p\rangle$.
Group translation takes any winning site to $+1$. The first coordinate
there must be positive, since signed axes are sites. Use the ray $(1,t)$.
Each site $(s,u)/4$ imposes $u\cdot t\le4-s$. The nearest neighbors
alone give paired spanning normals, hence a bounded outer polyhedron.
The verifier intersects every independent triple of their planes and
checks every feasible vertex against **all** other sites. By convexity
this proves completeness. The convex function $\|t\|^2$ attains its
maximum at a vertex. The winning dot squared is $1/(1+\|t\|^2)$.

| Code | Hull facets | Spherical Voronoi cells | $\cos^2\rho$ | One worst-case ray |
|---|---|---|---|---|
| $2T$ | 24 octahedra | 24 octahedra | $1/2$ | $(1,1,0,0)$ |
| $2I$ | 600 tetrahedra | 120 dodecahedra | $(7+3\sqrt5)/16$ | $(7+3\sqrt5,2,0,3+\sqrt5)$ |

The 600-cell has 120 vertices. Its dual, the 120-cell, has 600 vertices.
Transporting every local support counts each hull facet once per incident
site. The Gram matrices check the regular facets and the dual incidences.
The reported radii are sharp for these codes. They also minimize covering
radius among **finite subgroups of the same order**, using the classification
above. A cyclic group misses an orthogonal circle. A binary dihedral group
lies on two orthogonal great circles. Choose a direction with equal component
lengths on those circles, avoiding every site direction in each component.
Its best dot is strictly below $1/\sqrt2$. No unrestricted covering optimum
over arbitrary point sets is claimed.

### How close must the closest pair be?

Packing asks a different question. Minimize the largest dot of distinct
sites. For 24 antipodal points the twelve lines give centered projectors
$pp^T-I/4$ in dimension nine. An affine dependence gives two disjoint convex
combinations with the same value. Their inner product is nonnegative, so
some distinct lines have squared dot at least $1/4$. The 24-cell attains it.

For arbitrary 120 points the verifier checks a degree-17 linear programming
bound. Put $x=4t$, $s=1+\sqrt5$ and let $R(x)$ be monic with simple roots
$-s,\pm2,\pm(\sqrt5-1),0$. Use

$$
F(t)=(x+4)(x-s)R(x)^2
  \left(6x^3-25x^2-(89+5\sqrt5)x+384+24\sqrt5\right).
$$

The cubic is positive at both endpoints of $[-4,s]$. Its derivative opens
upward and is negative at $s$, so there is no interior minimum there.
Consequently $F\le0$ on the allowed off-diagonal interval. In the Chebyshev
basis $U_k(t)$ the coefficients are nonnegative, $c_0>0$, and
$F(1)=120c_0$. The kernel $U_k(\langle p,q\rangle)$ is the character of
the $k$th symmetric power of $SU(2)$ at $p^{-1}q$. Its sum over ordered
pairs is the squared Frobenius norm of the sum of the representation
matrices. Hence $N^2 c_0\le\sum F\le N F(1)$.

If 120 sites had largest dot strictly below $s/4$, equality would force
every off-diagonal dot to be a root of $Q(t)=(x+4)R(x)$. The first seven
nonconstant coefficients of $F$ are positive, so those seven character
sums vanish. Summing $Q$ now requires $120Q_0=Q(1)$, contradicted in the
exact ring. Thus $\varphi/2$ is optimal. The recurrence
$2tU_k=U_{k+1}+U_{k-1}$ with $U_{-1}=0$ makes every coefficient check integral.

## What is new here?

**N0** covers the quaternion, topology, solid-angle and finite-group facts,
the convex and linear programming arguments, and the mathematical bounds.
The repository already implements Hamilton multiplication, the right Hopf
action and a binary icosahedral construction. The new code uses their
coordinate conventions and tests agreement with the existing group.

**N1** denotes the local engineering contribution. It combines a rational
interpolation certificate, signed horizontal transport, explicit worst-case
directions, independent native verification and a measured vector path.
No priority claim, formal proof build or end-to-end application speedup
is implied.
