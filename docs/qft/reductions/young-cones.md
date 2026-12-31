# Light cones of the full Young Fourier transform

Write $w=\lceil\log_2(n+1)\rceil$ and $N=nw$. All logs below are
base two. The [manuscript](../hexagon/main.tex) uses one-line inputs
$g(1),\ldots,g(n)$ and the real Young transform
$$
 F_n|g\rangle=\sum_{\lambda,P,Q}\sqrt{d_\lambda/n!}\,
      \rho_\lambda(g)_{P,Q}|\lambda,P,Q\rangle .
$$
Here $P,Q$ list the row and column of each label. We use ordinary
one-based binary words of width $w$ for values and coordinates, with
bit zero least significant. A separate shape field is allowed. The
words of either tableau already determine the shape.

Take a unitary circuit with $G$ two-qubit gates in $d$ layers of
disjoint pairs. Allow arbitrary connectivity, static layouts,
one-qubit gates for free, and any number of clean ancillas. Assume
operator-norm error $\delta\le 1/4$ on the legal input isometry,
including final work. In fact the light-cone argument works for
$\delta<\sqrt{2-\sqrt2}$.

**Theorem.** There are $M=(1-o(1))N$ input bits and $K=2N-O(n)$
output bits of $P$ such that every one of those inputs has a directed
circuit path to every one of those outputs. In particular for large $n$,
$$
 2^d\ge\max(M,K),\qquad
 G\ \ge\ \frac{MK\log\max(M,K)}{2^{d+1}}.                 \tag{1}
$$
Thus $d\ge\log N+1-o(1)$. At depth $d\le\log N+s$ the gate lower
bound is $(1-o(1))N\log N/2^s$. For example at $s=O(1)$ this gives
$\Omega(n\log^2 n)$, and at $s\le(1-\eta)\log\log N$ it gives
$\Omega(N(\log N)^\eta)$ for fixed $0<\eta<1$.
The depth restriction matters for these superlinear bounds.
The [flow argument](young-flow.md) uses the same set of output bits
without a depth restriction.

The main step exhibits two legal superpositions related by a single
input phase flip. The indicated tableau bit has opposite deterministic
outcomes on the two states. This works even for high coordinate bits
that are almost always zero on a random permutation.

## 1. A single input bit and a single output bit

Let $i=m+1\le n$, choose $t\ge2$, and put
$$
             c=2^{t+1}-1,\qquad r=c-1.
$$
Suppose $m\ge r+2$ and each bit value of bit $b$ occurs at least
$r/2+1$ times among $1,\ldots,m$. For **every** input slot $j$,
the bit $b$ of $g(j)$ must reach bit $t$ of the row of label $i$
in $P$, and also bit $t$ of its column.

Write $B_j|g\rangle=(-1)^{\mathrm{bit}_b(g(j))}|g\rangle$.
Let $A$ be the pullback by $F_n$ of the output Pauli $Z$ on the
specified row bit. We will construct a legal unit vector $v$ with
$$
                Av=v,\qquad A B_jv=-B_jv.                  \tag{2}
$$
If no directed path exists, the backwards conjugate of any observable
on that output is supported away from the input bit. It commutes with
$B_j$. Hence the actual bit distributions on $v$ and $B_jv$ agree.
For either state the overlap of the actual and ideal unit vectors
has real part at least $1-\delta^2/2$. The probability of the
correct bit is therefore at least $(1-\delta^2/2)^2>1/2$ on both
states, contradicting (2).

### Reduction to the regular representation of the first $i$ letters

Left translation by $a$ acts by $\rho_\lambda(a)$ on $P$, directly
from the transform formula. For a partition $\alpha$ of $a$, let
$E_\alpha^{(a)}$ project onto the $\alpha$-isotypic part for the left
action of $S_a$ on the first $a$ letters. By the ordinary Young
branching rule, restricting a Young representation one step splits
it according to the removed corner, with one copy of each predecessor.
In the tableau basis the summands are exactly the spans of the
corresponding tableaux. In particular
$$
 A=\sum_{\mu\vdash m,\ \lambda=\mu+\square}
  (-1)^{\mathrm{bit}_t(\mathrm{row}(\lambda/\mu))}
                  E_\lambda^{(i)}E_\mu^{(m)}.              \tag{3}
$$
These projectors commute and belong to the left group algebra of
$S_i$. Thus we can work in the copy of $\mathbb C[S_i]$ fixing all
later letters. It also suffices to take $j=i$. Right translation
$|g\rangle\mapsto|g\sigma\rangle$ with $\sigma(j)=i$ commutes with
$A$ and carries the phase at $i$ to the phase at $j$.

## 2. A hook with opposite signs on two branching steps

For a set $D$, denote by $H_D\subset\mathbb C^D$ the subspace of
coordinate sum zero. Write $H_m=H_{[m]}$. Use the two hooks
$$
 \nu=(m-r,1^r),\qquad \kappa=(m-r,1^{r-1}).
$$
The bottom box of $\nu$ is in row $c$, with bit $t$ equal to one.
Deleting it gives $\kappa$. Every addable box of $\nu$ is in row
$1,2$ or $c+1$, all with bit $t$ equal to zero.

We use $V_\nu=\bigwedge^r H_m$. To see the hook identification,
restrict $\bigwedge^q H_a$ to $S_{a-1}$. The decomposition
$H_a=H_{a-1}\oplus\mathbf 1$ gives exterior degrees $q,q-1$ on
$H_{a-1}$. For $1\le q\le a-2$ they are inequivalent irreducible
hooks by induction. The first summand is not preserved by
$(a-1,a)$, as seen by wedging $e_{a-1}-e_1$ with $q-1$ independent
vectors in $H_{a-2}$. Unitarity then excludes invariance of the
other summand too. The resulting irreducible has the unique Young
diagram containing both predecessors, $(a-q,1^q)$. Degrees zero
and $a-1$ give the trivial and sign representations, respectively.

Choose one left copy of $V_\nu$ in $\mathbb C[S_m]$. Its translates
by $t_k=(i,k)$, with $t_i=1$, lie on disjoint cosets $g(i)=k$.
Their orthogonal sum is a copy of
$\mathrm{Ind}_{S_m}^{S_i} V_\nu$ in the regular representation.
Indeed these cosets exhaust $S_i$ and left multiplication transports
the copies using the $S_m$ action on the fiber. For $x\in S_m$ the
identity $x t_k=t_{x(k)}x$ describes the action explicitly.
The input phase $B_i$ is scalar on each fiber.

In each fiber $k\le m$ choose the subspace
$$
 \bigwedge^{r-1} H_{[m]\setminus\{k\}}\ \hookrightarrow\ V_\nu
$$
by wedging with the unit vector along $e_k-\mathbf1/m$, orthogonal
to the displayed one-particle space. Here $\mathbf1$ is the all-ones
vector. These inclusions are equivariant as $k$ varies. Their sum
$$
 W=\bigoplus_{k=1}^m\bigwedge^{r-1}H_{[m]\setminus\{k\}}
       \ \cong\ \mathrm{Ind}_{S_{m-1}}^{S_m} V_\kappa
$$
is stable under $S_m$ and $B_i$. Write $\Pi$ for the projection
onto its unique $\nu$ summand. We claim
$$
                       A|_W=2\Pi-I_W.                       \tag{4}
$$
Indeed the ambient induced module contains only shapes $\lambda$
obtained by adding a box to $\nu$, by branching and Frobenius
reciprocity. On any $S_m$ copy of $\nu$ all the signs in (3) are
positive. Every other type $\mu$ in $W$ is obtained by adding a
different box to $\kappa$. The only possible $\lambda$ over both
$\mu$ and $\nu$ is their union. Its extra box over $\mu$ is
precisely the bottom box removed from $\nu$, so the sign in (3)
is negative. This proves (4) even if the ambient representation
has several copies of the same $S_m$ type.

## 3. A phase that exchanges the two eigenspaces on a witness

Let $\iota_k$ denote contraction with $e_k$ in the exterior algebra.
An explicit isometric embedding of the $\nu$ summand is
$$
 J:\bigwedge^r H_m\longrightarrow W,\qquad
                    (Ju)_k=r^{-1/2}\iota_k u .
$$
Contraction removes the $k$ coordinate and anticommutes with
contraction by $\mathbf1$, so its output belongs to the required
zero-sum exterior space. The map intertwines $S_m$ and
$\sum_k e_k\wedge\iota_k=rI$ in degree $r$. Thus $J^\dagger J=I$
and $\Pi=JJ^\dagger$ by multiplicity one.

Put $s_k=(-1)^{\mathrm{bit}_b(k)}$. On the containing exterior
algebra the operator $\sum_k s_k e_k\wedge\iota_k$ applies
$\mathrm{diag}(s_k)$ to one wedge factor and sums over all $r$
choices of factor. Its compression to $\bigwedge^r H_m$, divided
by $r$, is $J^\dagger B_i J$. Choose $r/2$ orthonormal zero-sum
vectors supported on the positive sign class and $r/2$ on the
negative class. The assumed cardinalities suffice. Their wedge $u$
has norm one. The sum on $u$ vanishes because half the factors
have each sign. Therefore
$$
             \Pi B_i Ju=0,\qquad \Pi Ju=Ju.
$$
Take $v=Ju$ in (4) to obtain (2).

For a column bit, apply the sign twist
$|g\rangle\mapsto\mathrm{sgn}(g)|g\rangle$ to the row witness.
It commutes with $B_j$ and conjugates each left action to its sign
twist, which transposes Young diagrams. Equivalently, in the
Young orthogonal formula transposing a tableau negates content
differences, and alternating basis signs across adjacent tableau
swaps negate the off-diagonal entries. Thus the two shapes in
(3) transpose together and the row becomes the column.

## 4. How many bits are forced?

Take $m_0=\max(8,\lceil n/w\rceil)$ and define two sets of physical
wires.

* $I_*$ contains bit $0\le b\le\lfloor\log m_0\rfloor-2$ of
  every input slot, restricted to the available bits.
* $P_*$ contains bits $2\le t\le\lfloor\log m\rfloor-3$ of
  **both** coordinates of every label $i=m+1$ with $m_0\le m<n$.

For these pairs $c+1\le m/4$. A complete period of bit $b$ has
length $2^{b+1}\le m/2$ and contains equal numbers of each value.
Complete periods in $[m]$ alone supply at least $m/4$ of each,
which suffices for §1. Consequently all $M=|I_*|$ bits reach all
$K=|P_*|$ bits. As $n$ grows,
$$
 \begin{aligned}
 M&=N-O(n\log w),\\
 K&=2\sum_{m=m_0}^{n-1}(\lfloor\log m\rfloor-4)_+
    =2N-O(n).
 \end{aligned}
$$
The omitted initial labels cost $O(m_0w)=O(n)$ bits. For the rest
use $\sum_{m=1}^n(w-\lfloor\log m\rfloor)=O(n)$ by Stirling's
formula.

**Complement on all legal labels.** For every ideal output, the
registers outside $P_*$ are supported in a common coordinate
subspace of dimension at most
$$
               2^{\,2N-K}\sqrt{n!\,2^{n-1}}
                       \ \le\ 2^{N/2+O(n)}.                 \tag{5}
$$
There are at most $2^{2N-K}$ possibilities for the remaining
physical bits of $P$. The full $Q$ determines the shape, work is
zero, and $\sum_{\lambda\vdash n} d_\lambda\le
\sqrt{p(n)n!}$ by Cauchy–Schwarz, with $p(n)$ at most the number
$2^{n-1}$ of compositions. Equation (5) makes no assumption about
the support of the implementation error.

## 5. Size versus depth

For each of the $MK$ pairs choose one directed path. From a fixed
input, code a path by which outgoing leg it takes at each two-qubit
gate it visits. The choices determine the path, since all intervening
wire segments are forced. The $K$ words form a binary prefix code
because reaching an output ends a path. By Kraft's inequality and
convexity their mean length is at least $\log K$. Reversing the
circuit gives the mean bound $\log M$ as well, and the depth is
at least both numbers.

A gate in layer $a$ can be reached by at most $2^a$ inputs and
can reach at most $2^{d-a+1}$ outputs. It lies on at most $2^{d+1}$
chosen paths. Counting the gate visits along all paths proves (1)
when $M,K>0$. For an empty set the corresponding path claim is
vacuous.

This count alone cannot force a superlinear size bound for all
depths. For example, for $L$ a power of two one can arrange paths
from $L$ inputs to all $L$ outputs by gathering groups of $2^s$
wires into one representative each in $s$ layers, using a butterfly
on the $L/2^s$ representatives, and reversing the gathering pattern.
The depth is $\log L+s$ and the number of gates is
$O(L+L\log L/2^s)$. This describes connectivity only and does
not implement the transform.

## 6. Finite verification recipe

The [finite checks](../../../tests/test_young_lower_bounds.py)
exercise the hook witness and the action on the induced module.
A small instance of §1 has $i=9$, $m=8$, $t=2$, $b=0$, $r=6$.
The two sign classes have four coordinates each. Choose orthonormal
bases of their zero-sum spaces and wedge the six vectors. In each
fiber form $\iota_k u/\sqrt6$, then wedge with the normalized
$e_k-\mathbf1/8$ to realize the vector in the induced module.
Check unit norm and $J^\dagger B_iJu=0$. To check the signs
independently, build the transposition matrices in the induced
module using the coset action. The Jucys–Murphy element
$\sum_{a<i}(a,i)$ has eigenvalue equal to the content of the last
box. The addable contents for $\nu=(2,1^6)$ are $2,0,-7$.
The bottom box removed from $\nu$ has content $-6$. The vector
$Ju$ must be supported on the first three eigenvalues and $B_iJu$
on the last one. This tests the two opposite signs without building
the full $9!\times9!$ Fourier matrix.
