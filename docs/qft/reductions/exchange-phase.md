# A parity factor in the split basis and the cost of routing it

15 December 2026. Write $F_N$ in the real Young convention and
$|\widehat g\rangle=F_N|g\rangle$. Set
$$
   D_{I,J}|\widehat g\rangle=(-1)^{|I\cap gJ|}|\widehat g\rangle,
       \qquad E=\{2,4,\ldots,2\lfloor N/2\rfloor\}.
$$
The [fixed phase reduction](mask-phase.md) asks for $D_{E,E}$.
Three results here distinguish that target from a contiguous split.

* In split LR coordinates the exact operator is a conjugated sign.
  On the rectangular channels it reduces to a **single exterior power**
  of a parity-conjugated Hahn matrix. At four equal margins there
  is also a parity selection rule in the output labels.
* Even granting perfect contiguous-split phases for free, converting
  them to the alternating phase by adjacent Young actions needs
  $\Omega(N^2)$ actions at a fixed split. With a polylogarithmic
  number of arbitrary interval splits the bound remains
  $\Omega(N^2/\operatorname{polylog}N)$. Sections 3 and 4 specify
  exactly which other operations are permitted. These lower bounds
  leave open general circuits using the tableaux as data.
* The fixed alternating phase suffices with
  **$16\lceil\log_2 N\rceil$ calls** at odd $N\in\{n,n+1\}$.
  For a variant with a cyclic binary sequence on the right, a
  **single right cycle action** and its inverse suffice for all
  routing. This version permits an arbitrary common right basis.

These are circuit reductions and restricted bounds. They do not
supply an unrestricted quasilinear implementation of $D_{E,E}$.

## 1. What a split implementation would have to do

For a pair of specified subsets $I,J$ order each side with its subset
first, preserving relative order within both parts. Decompose the two
Young carriers of shape $T$ in the split LR frames
$[S]\otimes[\alpha]\to[T]$ and $[R]\otimes[\beta]\to[T]$ for
the first and second sides respectively. Write $C$ for the joint
change **from** standard labels to split labels, including the two
stable permutations. The mask size condition is
$|S|=|I|,\ |R|=|J|$. In the [crossed array](../recoupling/square-recoupling.md#1-the-nine-shapes-and-the-six-multiplicity-indices)
the upper left corner $\kappa$ therefore counts the hits.
The full matrix is
$$
 C D_{I,J} C^\dagger
     =\bigoplus_{R,S,\alpha,\beta}
          I_{\rm carriers}\otimes
                 K\,\operatorname{diag}((-1)^{|\kappa|})\,K^\dagger.
                                                               \tag{1}
$$
Here $K$ has the dimension factors and six copy conventions of
[the crossed formula](../recoupling/square-recoupling.md). In the
[two-tree Fourier identity](../recoupling/recoupling-tree.md) use these
splits at the two roots. Every operation before the last crossing
preserves the size of the intersection of the two first children.
Immediately before that crossing its size is $|\kappa|$, so one
may insert the phase there. All earlier transformations then
cancel in the conjugation. This proves (1) including repeated
copies, without moving a physical branch label through the final
crossing. A change of input copy gauge within a fixed hit count
cancels from (1). A change of output gauge conjugates the operator.

In particular it is enough to synthesize the conjugated reflection.
Implementing the full crossed matrix is sufficient but can require
more information than this reflection. Two other costs in using
(1) are the conversion between ordinary and split tableaux and
the routing of the masks into that split. Neither is included
in charging the central matrix alone.

### Rectangular channels

Use the notation $p,u,M_0,H$ for the smaller height, the shift
$\max(0,r-a)$, the largest lattice site $p+\min(r,s,a,b)-1$,
and the positive-leading one-particle Hahn matrix of
[the rectangular theorem](../recoupling/crossed-hahn.md#1-statement).
The count of the input subset $X$ is $p$ and
$|\kappa|=\sum_{x\in X}x+p u-\binom p2$. Thus the entire
multiplicity operation in (1) is
$$
 (-1)^{p u-\binom p2}
        \bigwedge^p\!\left(H\,\operatorname{diag}((-1)^x)
                                      H^{\mathsf T}\right).    \tag{2}
$$
This follows by multiplicativity of the exterior power. The
constant sign matters under coherent controls on different margins.
The spin implementation costs $\widetilde O(p(M_0+1))$ gates on
compact subset labels. One antisymmetrization and its inverse
suffice around the individual particle operations. The faster
single-particle option in the [Hahn circuit](../recoupling/hahn-circuit.md)
can also be used here. For four equal square margins of side $p$,
the elementary charge is $\widetilde O(p^2)$ at total size $2p^2$.

For four identical rectangles the one-particle weights are symmetric
about $M_0/2$. Uniqueness and leading signs of the orthogonal
polynomials give $H_{y,M_0-x}=(-1)^y H_{y,x}$. Reversing the sum
over $x$ shows that the one-particle entry between $y$ and $z$
vanishes unless $y+z\equiv M_0\bmod2$. Hence if $M_0$ is even
the two output subsets in a nonzero matrix element of (2) have
equal numbers of odd sites. If $M_0$ is odd the odd-site count
of one equals the even-site count of the other. In both cases
this follows termwise in the determinant. For the equal square
$M_0=2p-1$ the kernel swaps the two one-particle parity subspaces.

## 2. Fewer calls to the fixed alternating phase

Let $N\ge3$ be odd, $b=\lceil\log_2 N\rceil$. For any mask $I$ set
$u=|I|\bmod2$ and $I'=I\oplus u\mathbf 1$. This mask is even.
Over $\mathbb F_2$ write
$$
 I'=\sum_{i=1}^{N-1} t_i(e_i+e_{i+1}),
          \qquad t_i=\sum_{a\le i}I'_a \pmod 2 .
$$
Let $P_0,P_1$ swap the selected disjoint edges of even and odd
starting position, respectively. Every edge straddles $E$. The
two occurrences of $E$ cancel in
$$
               I'=P_0 E\oplus P_1 E.
$$
Thus for a fixed right column $J$ we have
$$
       D_{I,J}=(-1)^{u|J|}
           (L_{P_0}D_{E,J}L_{P_0}^\dagger)
           (L_{P_1}D_{E,J}L_{P_1}^\dagger).                  \tag{3}
$$
The formulas apply in superposition. If both masks are variable,
making both corrected masks even gives four calls to $D_{E,E}$,
with the scalar correction of [the earlier reduction](mask-phase.md#1-moving-an-alternating-mask-by-local-swaps)
using the two new complement bits. Only one variable side is needed
below.

Give the adjacent pairs $(2i-1,2i)$ the $b$-bit codes
$i,(2^b-1)\mathbin{\mathrm{XOR}} i$ for $1\le i\le(N-1)/2$.
Assign the last point the zero code. The first codes have high
bit zero and are distinct and nonzero. Their complements have
high bit one. Each column $J_j$ therefore chooses one endpoint
of every pair and excludes the singleton. It equals $Q_j E$ for
one disjoint adjacent layer $Q_j$. Conjugating by that right
layer supplies $D_{E,J_j}$ from $D_{E,E}$.

A Walsh sandwich of (3) on $I$ XORs the full subset $gJ_j$ into
the mask register on input $|\widehat g\rangle$. Repeat for all
columns. At position $a$ the bits are exactly the code of
$g^{-1}(a)$. The resulting copying operation is
$$
     A:\quad |\widehat g\rangle|0\rangle
          \longmapsto |\widehat g\rangle |g\rangle ,
$$
using $2b$ fixed calls, including deterministic decoding. This
copies the classical label of an orthogonal basis into a separate
register. It does not recover an unknown state from one copy.

Take the trivial Fourier label, which is the uniform superposition
of $|\widehat g\rangle$. Apply $A$, replace input $h$ padded by
fixed points by $g^{-1}\bar h$ via reversible multiplication, and
apply $A^\dagger$ to the hidden register and the decoded $g$.
The result is exactly
$$
          U|h\rangle=\frac1{\sqrt{N!}}
             \sum_g |\widehat g\rangle|g^{-1}\bar h\rangle .
$$
In particular the copy of $g$ has been erased, also for an entangled
$h$. This is the isometry (6) of
[the fixed phase reduction](mask-phase.md#2-reading-a-hidden-permutation-without-measuring-it).
The [four-use decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
now costs $16b$ fixed calls with adjoints, plus $\widetilde O(N)$
other gates. Variable matching layers use the adjacent Young
two-term formula in parallel on disjoint pairs. Sorting suffices
for codes, inverses, multiplication and reversible cleanup.
There is no controlled fixed-phase call. Clean error $\epsilon$
follows by telescoping using a sufficiently small constant times
$\epsilon/b$ per call, with the remaining precision distributed
over the polynomially many primitive gates.

### A right basis requiring only a cycle

Take instead $N=2^b-1\ge n$ minimal, with $n\ge2$, so $N\le2n$.
There is a cyclic binary sequence of length $N$ whose successive
$b$-bit windows contain all nonzero binary words exactly once.
Use the directed graph with $(b-1)$-bit vertices and edges the
$b$-bit words from their prefix to their suffix. Delete just the
all-zero loop. In-degree equals out-degree at every vertex and
the graph is connected, since appending ones leads to the all-ones
vertex and appending any desired word from there reaches its
destination without using that loop. An Euler tour gives the
sequence. This is public circuit data constructible in
$\widetilde O(N)$ classical time.

Let $J$ be its one-set. The $b$ required code masks are successive
cyclic shifts of $J$, up to reversing bit order. Thus it suffices
to have $D_{E,J}$ and the right action of a single $N$-cycle in
a **common** Fourier encoding with a standard left Young tableau.
The remaining right basis may be arbitrary. The fixed preparations
and decoder use only the trivial label and the left action.
The cycle and its inverse are called $O(b)$ times by visiting
successive shifts in order and cancelling adjacent powers between
phase calls, since the left actions commute with the right shifts.
Equivalently use $O(b^2)$ calls with no such cancellation. In
the ordinary Young basis even one full cycle needs only $N-1$
adjacent generators. In a split LR basis adapted to $J$, low
cost of the cycle would be an additional hypothesis.

## 3. A quadratic obstruction for fixed contiguous routing

We give the routing model explicitly. The Fourier register has the
two standard tableaux of size $N$. Arbitrary ancillary systems
are allowed. Write $R_{ij}$ for right multiplication by the
transposition $(ij)$ and $J_j=\sum_{i<j}R_{ij}$. Let
$k=\lfloor N/2\rfloor$ and
$$
       A=\frac1Z\sum_{j\le k}(k+1-j)J_j,\qquad
                  Z=\binom{k+1}{3}.                           \tag{4}
$$
Use $N\ge4$. This is a convex average of right transpositions,
diagonal in the right Young tableau by contents. It has norm one
and eigenvalue one on the trivial label. All of the following
operations are free in this model.

* Any operation commuting with the right $S_{[1,k]}$ action,
  including every $D_{I,[1,k]}$ for arbitrary coherent $I$ and
  every operation on the left coming from a group action.
* Arbitrary operations that leave the right tableau fixed,
  even controlled by that entire tableau.
* The global sign-character gate, transposing both Young tableaux
  with their reading signs. It negates $A$, hence preserves $A^2$.

The first two families preserve $A$. We can enlarge the free set
to all unitaries commuting with $A^2$. A charged operation of
length $\ell$ may arbitrarily change the right tableau order in
a **single consecutive interval** of $\ell$ labels, keeping all
outside cells and the set of inside cells fixed. Left labels
and workspace can participate arbitrarily within these sectors.
A coherent choice of interval of public maximum length $\ell$
is also allowed with the selector unchanged.

For such an operation $V$, $\|[A,V]\|=O(\ell^2/N^2)$. Indeed
extend the coefficients in (4) by zero past $k$. They vary by
at most $\ell$ over the interval. Subtract a common coefficient
times the sum of its contents, which is scalar on every fixed
outside and inside-cell sector. The remaining norm there is at
most $\ell^2 N/Z$ since each content has magnitude below $N$.
The same commutator bound holds for $A^2$ by the product rule.
We show that a circuit for $D_{E,E}$ of fixed clean error
$\epsilon<1$ must satisfy
$$
                           \sum_t\ell_t^2=\Omega_\epsilon(N^2).
                                                               \tag{5}
$$
Thus even perfect access to the entire central operation at a
fixed contiguous split, when it preserves the right subgroup
action, cannot remove the routing cost in this model. A basis
conversion that acts on the internal coordinates of that subgroup
need not be free.

### A common witness estimate

For any nonnegative weights $w_{ij}$ summing to one over $i<j$
let $A=\sum w_{ij}R_{ij}$ and
$\alpha=\sum_{i\equiv j\bmod2}w_{ij}$. Write
$\phi=D_{E,E}|{\rm triv}\rangle$. Terms of the same parity
fix $\phi$. Two distinct mixed pairs $e,f$ have
$\langle R_e\phi,R_f\phi\rangle$ equal to
$-k/\binom N2$ if they share an endpoint, or
$\binom k2/\binom N4$ if they are disjoint. Indeed the two masks
obtained by swapping the endpoints differ on respectively two
or four letters. Under uniform $g$ their image is a uniformly
random subset of that size. Averaging the parity uses the
corresponding coefficient of $(1-z)^k(1+z)^{N-k}$ divided by
the subset count. Thus
$$
           \|(A-\alpha I)\phi\|^2
                 \le \max_{i<j}w_{ij}+O(1/N^2).               \tag{6}
$$
The shared-endpoint terms are nonpositive. For (4),
$\alpha\le1/2$, since at most half of the indices below any
$j$ have its parity. The largest weight is $O(N^{-2})$.
The observable
$$
               B=(A^2-\alpha^2 I)/(1-\alpha^2)
$$
has norm one, fixes the trivial input and has
$\|B\phi\|=O(1/N)$ by (6). On an output within $\epsilon$ of
the ideal state its norm is at most $\epsilon+O(1/N)$.
Each charged operation changes the norm on the state by at most
$\|[B,V]\|$. Telescoping proves (5).

The same cost applies to extracting a standard left Young index
in this register from an initially trivial label and arbitrary
workspace input, if all left irreps must be available at the end.
Choose an input of shape $\lambda$ with both width and height at
most $\lceil\sqrt N\rceil$ (fill rows in a square). Regardless of
the spectator on the right, all contents then have magnitude at
most $\lceil\sqrt N\rceil$. Formula (4) gives $\|A\|$ on that
shape of order at most $N^{-1/2}$. Use $A^2$ itself as the
progress observable, obtaining (5). This observation assumes
the extracted shape is the shape of the same physical register.
It does not bound decoders writing an unrestricted answer
elsewhere.

## 4. Many different cuts and a quantitative tradeoff

Now allow phases $D_{I,J}$ with arbitrary right masks. Charge
the number $r(J)$ of adjacencies where the mask bit changes.
For a coherent selector use the maximum over its choices. Let
$R$ sum these charges and let $S$ count individual adjacent
right actions. Free operations here are arbitrary operations
commuting with the whole right group, and the global sign gate.
An adjacent right query can be a controlled transposition or
an arbitrary unitary in its two spectral projections with work.
This section does **not** grant arbitrary right-tableau diagonal
operations. The witness is no longer diagonal there.

For $1\le L\le N-1$ put
$$
    w_{ij}=(L+1-j+i)_+/Z_L,\qquad
    Z_L=\sum_{d=1}^L (N-d)(L+1-d)=\Theta(NL^2)
$$
for $i<j$, and use $A,B$ of (6) at these weights. The alternating
sum over distances starts at the largest term with odd distance,
so $\alpha\le1/2$. The largest weight is $O(1/(NL))$.
Thus $\|B\phi\|=O(N^{-1/2})$ uniformly in $L$.
Conjugating $A$ by one adjacent swap changes only $O(L)$ pairs
of weights, each by $O(1/Z_L)$. Its commutator norm is therefore
$O(1/(NL))$. The spectral-projection version follows by writing
the query in the two projectors $(I\pm R_{i,i+1})/2$.
For a phase only pairs crossing the right mask can contribute
to the commutator. Across any one boundary there are at most
$d$ pairs at distance $d$. The total crossing weight is at most
$$
        \frac{r(J)}{Z_L}\sum_{d=1}^L d(L+1-d)=O(r(J)L/N).
$$
Each individual commutator norm is at most two. These bounds
also apply to $B$ up to an absolute factor. Therefore a circuit
approximating $D_{E,E}$ to fixed clean error $\epsilon<1$ has
$$
                  S+R L^2=\Omega_\epsilon(NL)
                            \quad(1\le L\le N-1).              \tag{7}
$$
Choosing $L$ a sufficiently small constant times $N/(R+1)$
gives $S=\Omega_\epsilon(N^2/(R+1))$ when $R=o(N)$.
In particular even a polylogarithmic number of moving contiguous
splits has nearly quadratic cost in adjacent routing. These are
bounds on the specified operations. They do not give a bound on
an arbitrary circuit for the alternating double-coset phase.

For the one-sided extraction variant, the same witness works
when $L$ exceeds a sufficiently large constant times $\sqrt N$.
In fact the unnormalized sum is the sum of all central
transposition sums on intervals $[a,a+L]\cap[1,N]$, including
shortened intervals at the ends. A pair at distance $d\le L$
occurs $L+1-d$ times. On any shape fitting a $\lceil\sqrt N\rceil$
square each interval has transposition sum of norm at most
$(L+1)\lceil\sqrt N\rceil$, by conjugating to a prefix and
summing its contents. Dividing the sum over $O(N)$ intervals
by $Z_L$ gives $O(\sqrt N/L)$. The argument with $A^2$ therefore
gives the same nearly quadratic bound for $R=o(\sqrt N)$.

[Small checks](../../../tests/test_exchange_phase.py) use the
[reference](../../../experiments/exchange_phase.py) to verify the
rectangular sign including the constant shift, the two-call
Walsh oracle and cyclic code, and both witness estimates against
direct permutation action. No register-access assumption in the
lower bounds is inferred from these finite calculations.
