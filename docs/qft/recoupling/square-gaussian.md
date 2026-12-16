# How far can one determinant carry a growing square?

15 December 2026. The [one-cell formula](../induction/exterior-lemma.md)
uses an exterior power of an interlacing matrix. There is a strong
obstruction to using a single exterior power for the entire
[open square](../routing/band-grid.md), even with sorted dense margins,
nonempty old edges and arbitrary phases on the basis labels.

Use one occupation mode per possible internal hit. In the inverse
direction an outgoing signed chain pair is supplied as a basis
input. Two different obstructions apply in this model.

* **Physical preparation.** For one such input, a normalized sum
  of $L$ Slater determinants has squared fidelity at most
  $L/\binom r{\lfloor r/2\rfloor}$. A determinant prepared on a
  larger space followed by projection onto the legal hit tables
  has exponentially small probability of preparing this state
  accurately.
* **Formula on the legal entries alone.** Even with no leakage or
  normalization requirement on the other entries, for a different
  input an exact formula requires exponentially many terms if
  each term is a fixed matrix minor selected by the occupied modes.
  This is a rank test on the squared moduli, so a common change
  of phase on each table costs nothing.

**Positive result.** The same family admits an exact reduction to
one ordinary $S_r$ QFT, with $\widetilde O(r^2)$ additional gates.
This illustrates why the obstruction to one determinant leaves a
representation-theoretic factorization open. The key is an explicit
phase for hole complementation on every closed mixed rectangle.

Here $r$ is proportional to the side of the square, and the ambient
size can be $\Theta(r^2)$. Both tests concern the full legal signed
sector. They leave open circuits exploiting narrower carrier seeds,
nonlinear changes of coordinates, interaction-dependent determinants,
or a factorization through other representations. Slater rank is
not a bound on general quantum gate count.

## 1. A dense core inside a genuinely open square

First take a closed $r\times r$ grid with all run lengths $r-1$,
V on the image axis and H on the domain axis. Every legal table
is the complement of a permutation matrix. The
[closed skew Howe identification](square-recoupling.md)
identifies its amplitudes, up to basis phases and complementary
chain labels, with those of the singleton grid on the holes.
In particular the moduli are ordinary $S_r$ Fourier coefficients.

For clarity, in the exterior algebra of the $r^2$ sites, Hodge
duality takes a subset to its complement, up to sign. The group
action on the dual carries the determinant twist. At each $i$-row
prefix the occupied rectangle is $i\times r$, so dualizing the
highest weight reverses and negates its parts, and the twist adds
$r$ to each of the $i$ parts. Transpose the result for a V chain.
Equivalently, pad a singleton V shape at step $i$ to $r$ parts and
take its rotated complement in $(i^r)$. An H shape at step $j$
takes its rotated complement in $(r^j)$. At a closed square each
pair of Gelfand–Tsetlin chains labels a single line. This fixes the
moduli without choosing any sign convention.

### A signed complement identity without a choice of GT gauges

The following direct proof gives the phase needed for a circuit.
Use a general closed $u\times v$ binary table with V row sums
$m_i$ and the star-last convention. Complementing the table and
every vertex at $(i,j)$ in the rectangle $(i^j)$ changes a matrix
element with original final shape $\lambda$ by the sign
$$
 (-1)^{\,u\binom v2+
       \sum_i[m_i(v+1)-\binom{m_i+1}{2}]+\sum_a a\lambda_a}.
                                                               \tag{4}
$$
The shapes have width at most $i$ and height at most $j$, because
they are reached by $i$ vertical or $j$ horizontal strips. Rotating
the complement preserves the local strip constraints with the
corresponding complementary active lengths.

At a cell use southwest and northeast shapes $R,S$ and
northwest and southeast shapes $\kappa,T$. Index the **full**
interlacing matrix by $j$ values $x_a=S_a+1-a$ and $j-1$
values $y_a=R_a-a$ plus the star. The bound on the height of $S$
permits $j$ rows. The extra padding pair $x_{j+1}=y_j=-j$ is
omitted. Use increasing numerical order, star last. Keep forced
ties as $+1$ wires and blocked ties as $-1$ wires. Blocked ties
are never selected. This is the continuous limit of strict
interlacing with the ordinary Cauchy sign $\operatorname{sgn}(x-y)$.
Indeed a coinciding adjacent pair acquires modulus one by the
residue formula and all other entries of that row and column
vanish. The determinant of the full matrix is $(-1)^{j-1}$.
In the connected strict chamber send each $y$ down to its lower
neighbor and the star to the highest row to read off this sign.

Under complement the finite lists reflect about $(i-j)/2$,
that is, each node $z$ becomes $i-j-z$. The ordinary matrix
entries change sign and star entries keep their sign, before
reversing the finite orders. This also interchanges the two
types of ties. Let $e_a=R_a-\kappa_a$ and $f_a=T_a-S_a$.
In reflected coordinates the $e$ and $f$ choices and the star
bit $s$ are all complemented. Write $h=\sum_a f_a=\sum_a e_a+s$
and $d=j-h$. Jacobi's complementary-minor identity for an
orthogonal matrix contributes the determinant sign and the
parity of the selected row and column index sums. In one-based
indices the latter is
$$
 \sum_a(j-a)e_a+js+\sum_a(j+1-a)f_a
 \equiv h+\sum_a a(e_a+f_a)\pmod2 .
$$
Reversing $d$ rows, reversing $d-1+s$ finite columns and negating
the finite columns contributes
$\binom d2+\binom{d-1+s}2+d-1+s\equiv ds\pmod2$.
The total cell exponent is thus
$$
 j-1+h+(j-h)s+\sum_a a(e_a+f_a).
$$
The weighted edge terms cancel in pairs along each V run, leaving
only the final weighted shape. In row $i$, $h$ is the cumulative
hit count through column $j$. Summing $h+(j-h)s$ gives
$m_i(v+1)-\binom{m_i+1}{2}$, regardless of the hit positions.
All histories acquire the same sign, proving (4) after summation.

Thus for a closed dense rectangle with $D$ holes, one may instead
use the closed transform on the holes. A row-array encoding of the
two chains costs $O(uv)$ entries, with at most $v$ per V prefix
and at most $u$ per transposed H prefix. Complement and phase
then cost $\widetilde O(uv)$ gates. For permutation holes the
smaller transform is exactly an ordinary $S_r$ QFT.

### Adding the old edges

Take $p\ge1$, $t=r+p$, and both outside endpoints $(p^p)$.
Give each axis $r$ ordinary runs of length $t-1$ and $p$ special
runs of length $t+p$, initially placing the special runs last.
A special run needs at least $p$ old boxes, since it can have at
most $t$ hits. This exhausts all $p^2$ available old boxes on
each side. Thus the old central corner is empty, the old chains
are uniquely forced by full columns or rows of the old square,
and all sites incident to a special run are hits. What remains
is precisely the dense core. Taking $p=r$ gives all run lengths
of order $r$ and two old edges of size $r^2$.

Process the core first. Every subsequent crossing is a scalar
on its local sector. To see this, let $R,S$ be the southwest
and northeast neighbors of the cell, $T$ the new southeast
shape. Horizontal interlacing gives $T_{j+1}\le R_j$ and the V
strip gives $T_1\le S_1+1$. On a special column after $i$ rows
the H addition has length $p+i$. The shape above starts at
width $p$ and grows by at most one per row, so $S_1\le p+i-1$.
Consequently
$$
    |T|=|R|+p+i\le |R|+S_1+1\le |R|+p+i .
$$
Every inequality is tight, so $T=(p+i,R)$. Reading this in reverse
also determines the prior H step by deleting its first row.
More explicitly, its incoming corner $\kappa$ satisfies
$S_{j+1}\le\kappa_j$ and $|S|-|\kappa|=p+i-1$, hence
$\kappa=(S_2,S_3,\ldots)$. The same conclusion about the
one-dimensional block follows from the extremal output size.
On a special row in an ordinary column transpose this argument.
These cover the entire frame, including its southeast square.
The original core transform therefore survives up to signed
relabeling.

### Sorted runs and the signed circuit

One may also place the special runs **first**, making both lists
nonincreasing. Every special column still gives $T=(p+i,R)$,
with $i$ now the full row index. Every special row gives the
transposed rule $T'= (p+j,S')$, where primes here denote
partition transpose. Consequently the core vertex at ordinary
indices $(i,j)$ with unframed shape $\nu$ is now
$$
       \big((2p+i)^p,\;\nu+(p^{p+j})\big).                  \tag{5}
$$
Here $\nu$ is padded with zeros. On the two initial core edges
this follows by the forced rows and columns. At an ordinary
crossing, (5) gives $p$ extra forced nodes above the core and
$p$ blocked nodes below it, with exactly the original free nodes
because the simultaneous shift of rows and columns preserves
contents. Thus the local exterior formula inductively yields
(5). In the selected minor, the $p$ forced wires follow the
ordinary finite coordinates and precede the possible input
star, so they introduce the sign $(-1)^{ps}$. The total core
twist is trivial because there are $r(r-1)$ core hits.

In either frame order a special cell contributes $(-1)^{h-1}$,
where $h$ is its V length including the present hit. At a special
column $\kappa=(S_2,S_3,\ldots)$, so $x_{a+1}=\kappa_a-a$.
Every omitted $y_a$ is blocked against $x_{a+1}$, at the same
increasing-order rank. Jacobi's identity and the $-1$ wires
therefore give $(-1)^{h-1}$. At a special row the V additions
use every row, so the entire local matrix is selected with
the same sign, using $h$ rows and $h-1$ finite columns. This
argument uses full interlacing lists at the actual local heights.

Write $t=r+p$. Each special V run contributes
$\sum_{j=1}^t (p+j-1)$ to the sign exponent. In an ordinary
V run the special columns contribute $\binom p2$ when first
and $p(r-1)+\binom p2$ when last. The difference over all
ordinary runs is even. Thus the frame sign in either order is
$$
                     (-1)^{p^2t+p\binom t2+r\binom p2}.       \tag{6}
$$
Extract the holes in the ordinary submatrix, convert to a
permutation by sorting, transform it, apply (4) and (6), then
complement and pad the chains by the deterministic formulas.
All conversions have explicit inverses. Each prefix has $O(t)$
rows and the transpose is obtainable by sorted ranks or interval
counts. This gives a clean cost
$\widetilde O(t^2)+F(r)$ with the same accuracy as the one
ordinary QFT.

### Any number of holes in a framed core

The same reduction works for **arbitrary binary cores** of side
$r$ and prescribed margins. Let $M$ be the number of core hits,
give each ordinary run length $p$ plus its corresponding core
margin, and keep the special runs and old endpoints as before.
The special margins still force all old boxes and every incident
hit. All interlacing arguments and the shape rule (5) are unchanged.
The extra sign relative to (6) is $(-1)^{pM}$. With special runs
first it comes from moving the star past the $p$ forced modes.
With special runs last it comes from counting the $m_i$ earlier
hits in each of the $p$ special columns of ordinary row $i$.
The [tests](../../../tests/test_square_gaussian.py) check this phase on
every binary core through $3\times3$, in both orders.

For $D=\min(M,r^2-M)$, transform the sparser of the hit and hole
tables. When using holes, apply (4) with their margins and
their output shape. The [signed-orbit construction](../induction/two-dimensional.md)
embeds the $D$ entries by sorted shuffles, applies the ordinary
$F(D)$ and compresses the two signed chains. For fixed margins,
even the earlier single-deletion conversion costs
$\widetilde O(D^{3/2})$ by summing over the run lengths.
If the margins vary coherently, use a public bound on $D$,
pad each dyadic length class $H$ with $O(D/H)$ run slots and
recover their routing using the margins. Reversible bit and shape
complementation, frame bookkeeping and phase evaluation cost
$\widetilde O(t^2)$ with $t=r+p$. The total is
$$
                  \widetilde O(t^2+D^{3/2})+F(D).
$$
Using the $\widetilde O(D^{5/2})$ circuit of
[Rajakumar, Rathore and Zhou](https://arxiv.org/abs/2612.17325),
this is subcubic in $r$ for $p=O(r)$ and $D=O(r^{6/5-\epsilon})$
with any fixed $\epsilon>0$. In particular $p=r$ and $O(r)$
holes give $\widetilde O(r^{5/2})=\widetilde O(n^{5/4})$
at ambient size $n=\Theta(r^2)$. The improvement uses the
forced old edges and sparse complement. It gives no corresponding
bound for a general half-filled square or arbitrary old edges.

## 2. A robust state obstruction

The trivial irrep row of the singleton Fourier transform, after
the identifications above, gives the inverse target
$$
 |\psi\rangle=\frac1{\sqrt{r!}}\sum_{\pi\in S_r}
       e^{i\theta_\pi}|\{(i,\pi(i)):1\le i\le r\}\rangle
$$
in the **hole** modes. All phases can be arbitrary. Passing
between holes and particles preserves decomposability by Hodge
duality. Fixed occupied spectator modes can be contracted out,
and empty ones projected out. On a Slater determinant such a
contraction is zero or another decomposable wedge, as is seen by
putting a basis of its occupied subspace in echelon form against
the fixed coordinates.

Let $b=\lfloor r/2\rfloor$ and $C=\binom rb$. Split a basis wedge
isometrically into its $C$ decompositions into $b$ and $r-b$
particles, with shuffle signs and normalization $1/\sqrt C$.
A Slater determinant then has Schmidt rank $C$ by using an
orthonormal basis of its occupied space. A sum of $L$ has rank
at most $LC$.

The split of $\psi$ is block diagonal up to a permutation. The
left particles use a row set $I$ and a column set $J$, each of
size $b$. The other particles must use precisely the two
complements, so different blocks have orthogonal supports on
**both** sides. Each block has squared norm
$$
       \frac{b!(r-b)!}{r!\,C}=\frac1{C^2}.
$$
All squared Schmidt coefficients are therefore at most $1/C^2$.
Projection onto any $LC$-dimensional left subspace captures at
most $L/C$ total probability. This gives the claimed squared
fidelity bound. It holds also for a normalized output on a larger
space with the target ancillas fixed, since projecting just the
fixed ancillas contracts the norm.

In particular, if a Slater state is projected onto the legal
tables and then normalized, the success probability times the
conditional squared fidelity is at most $1/C$. A free postselection
onto the permutation subspace would change the computational model.

### Allowing pairing

There is also a constant error obstruction for a single pure
fermionic Gaussian preparation allowing pair creation. In the
[canonical paired form, Eq. (15)](https://arxiv.org/pdf/0810.4772#page=4)
the number of particles is a fixed offset plus twice a sum of
independent Bernoulli variables with parameters $p_i$. Include
any fixed filled orbitals in the offset. A fixed configuration of
these pair occupations is a Slater determinant after a passive
mode rotation.

Let $F$ be the squared fidelity with the fixed-number target,
including fixed ancillas. If $F>1/2$, the probability of the
required particle number is at least $F$, so the parity bias
of the number of occupied pairs is at least $2F-1$ in modulus.
Thus the most probable pair configuration has probability
$$
 \prod_i\max(p_i,1-p_i)\ge\prod_i|1-2p_i|\ge 2F-1 .
$$
Its squared overlap with the target is at most $1/C$ by the
previous result, or zero at the wrong particle number. The
triangle inequality for pure-state trace distance now gives
$$
 \sqrt{1-1/C}\le (1+\sqrt2)\sqrt{1-F}.
$$
This also holds trivially for $F\le1/2$. This estimate concerns
a physical Gaussian output. It does not rule out a Pfaffian
identity specified only on legal entries with no norm constraint.

## 3. A rank obstruction even for unnormalized minors

The preceding target admits a simple formal determinant on
legal entries alone. For example, assign the row vector $e_i$
to every hole at $(i,j)$, then select all hole rows. The resulting
determinant has constant modulus on permutations. This motivates
a different test using a nontrivial Fourier coefficient.

Fix an outgoing boundary. Suppose the amplitude for each
permutation of holes is, up to an arbitrary common phase function
of the table, a sum of $L$ determinants
$$
  f(\pi)=\sum_{\ell=1}^L c_\ell
     \det[W^{(\ell)}_{(i,\pi(i)),a}]_{1\le i,a\le r}.       \tag{1}
$$
Each matrix can depend arbitrarily on the fixed boundary and
outside data. Ordering the chosen holes by row fixes an orientation.
The same test works for minors selected by the occupied sites,
since complementary maximal minors are the Plücker coordinates
of the complementary subspace up to a scalar and the common
shuffle signs. Extra fixed rows can first be contracted away.
This does not cover a matrix that changes globally with $\pi$.

Set $r=3k$. Use the identical left and right standard tableau
of rectangular shape $(k,k,k)$ filled by successive columns.
For $\sigma,\tau\in S_k$, use permutations $\pi_{\sigma,\tau}$
that move the first letter of every triple by $\sigma$ and the
last two together by $\tau$. The modulus of this Fourier
coefficient divided by its modulus at identity is
$$
                   3^{\#\mathrm{cycles}(\sigma^{-1}\tau)-k}. \tag{2}
$$
Indeed the tensor product of $k$ normalized three-body alternating
tensors on $\mathbb C^3$ transforms under $GL_3$ by $\det^k$.
It belongs to the indicated Specht sector by Schur–Weyl duality.
It transforms by the sign on each triple. A chain to a three-row
rectangle by vertical strips of size three is unique, forcing the
column-filled tableau. Across its first site and the last pair,
one alternating tensor has three equal Schmidt coefficients, all
$1/\sqrt3$, with the same ordered Schmidt bases in each triple.
The overlap under the two permutations is the normalized trace
of the relative permutation on $(\mathbb C^3)^{\otimes k}$,
which proves (2).

Group the $k$ first-letter rows of each determinant in (1)
together. Only these depend on $\sigma$, with the rest depending
only on $\tau$. Laplace expansion gives rank at most
$L\binom{3k}{k}$ for the coefficient matrix indexed by
$(\sigma,\tau)$. Its entrywise squared modulus has rank at most
$L^2\binom{3k}{k}^2$, by multiplying the rank-one terms with
their conjugates. Table phases disappear.

By (2) this last matrix is a positive scalar multiple of
$K_{\sigma,\tau}=9^{\#\mathrm{cycles}(\sigma^{-1}\tau)}$.
Its trace is $k!\,9^k$ and
$$
 \|K\|_F^2=k!\sum_{\pi\in S_k}81^{\#\mathrm{cycles}(\pi)}
     =(k!)^2\binom{k+80}{80}.
$$
The equality follows by inserting the next letter in an existing
cycle or starting a new singleton cycle. The trace bound
$|\operatorname{tr}K|\le\sqrt{\operatorname{rank}K}\|K\|_F$
therefore implies
$$
 L^2\ \ge\
 \frac{81^k}{\binom{k+80}{80}\binom{3k}{k}^2}
 \ \ge\ \frac{(16/9)^k}{\binom{k+80}{80}}.                 \tag{3}
$$
For the last inequality use $\binom{3k}{k}\le(27/4)^k$.
Thus exponentially many terms are required. The first bound
exceeds one by $k=337$. If all tested coefficient moduli have
relative error at most $\eta<1$, multiply the right side by
$((1-\eta)/(1+\eta))^4$ using the same trace and norm argument.
That statement uses entrywise relative error. It cannot be
converted directly to a lower bound for constant-error circuits
because the tested entries can carry little total mass.

## 4. Checks

The [reference calculation](../../../experiments/square_gaussian.py)
sweeps the actual open cells starting from the full old edge
data. The [tests](../../../tests/test_square_gaussian.py) verify (4) on all binary tables through $3\times3$ in the
listed aspect ratios and compare signed amplitudes against
complemented singleton chains on every permutation through
$r=4$, special runs first and last. They check (2) for every
pair of permutations through $k=3$ on the framed squares with
$p=r$, the split with arbitrary phases and the exact arithmetic
in (3). Run

    .venv/bin/python -m experiments.square_gaussian
    .venv/bin/python -m pytest -q tests/test_square_gaussian.py
