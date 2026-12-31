# A physical cell with a long row or column on each axis

Use the [matched replacement](merge-telescope.md#3-which-unitaries-can-be-dropped)
on a permutation of $m$ letters with arbitrary cuts. Put
$$
 h(b)=|b|-\max(b_1,b^\top_1),\qquad h(\varnothing)=0 .
$$
On each axis allow either child to have a long row or column.
More precisely impose
$$
 \min(h(R),h(\beta))\le k,\qquad
 \min(h(S),h(\alpha))\le k,\qquad
 \max_{\lambda\in\{R,S,\alpha,\beta\}}\operatorname{Durfee}(\lambda)\le d.
                                                               \tag{1}
$$
Here $R,\beta$ are the position children and $S,\alpha$ the value
children. These are ordinary representation types. Allow
superpositions over the types, all four carriers, all hits
and all multiplicities.

**Proposed circuit.** There is one family of matched copy bases
for which the replacement on (1), extended by the identity on
its orthogonal complement, costs
$$
              \widetilde O\big(m\,\operatorname{poly}(d+k+1)\big)
                                                               \tag{2}
$$
bounded-arity gates, including logarithms of inverse clean error.
The input and output are physical permutations. No LR labels are
supplied. Empty cuts use identity. For polylogarithmic $d,k$
the cost is quasilinear, even with balanced cuts. The identity
extension is a way to implement this part of the gate. Using it
in place of the missing sectors would invalidate grid cancellation.

The key freedom is to define the ordinary copy basis by a polar
on a **compressed** set of paths. Its relation to a previously
chosen copy basis never needs to be computed. The circuit uses
the [promised hook transforms](../growth/hook-recursion.md).
A separate [rewiring construction](merge-limit.md) bypasses
Fourier calls on a different, single-orbit promise.

## 1. Reduction to one fork

In the array
$$
 \begin{array}{cc|c}
 \kappa&\eta&S\\
 \xi&\omega&\alpha\\ \hline
 R&\beta&T
 \end{array}
$$
there are four incoming and two outgoing binary couplings.
Every incoming coupling has at least one child with $h\le k$.
For example both corners of $R$ are contained in their respective
value margins by LR containment, and one value margin has $h\le k$.
The other cases follow by switching axes or children. For the
outgoing couplings this is (1) directly.

Write the two children as $a,b$ and parent as $t$. All shapes,
including $T$, have Durfee size at most $D=d+k+1$. Indeed one can
add to the other child a single long horizontal or vertical strip
and then at most $k$ boxes. This follows by restricting the long
child to its first row or column and the remaining singletons,
then inducing in stages. Interlacing bounds the increase at the
strip by one. Every subdiagram of such a parent also has Durfee
size at most $D$ and at most $2D$ distinct positive parts.

For now take the second child $b=(r,b_2,\ldots)$ with $s=|b|-r\le k$
and $r\ge1$. Use row reading as the fixed second tableau $j_0$.
The first tableau is the prefix of the parent. A classical copy
label $e$ is a standard skew word of $t/a$ rectifying to $j_0$,
as in the [binary crystal convention](merge-six.md#3-making-all-the-deformed-labels-classical-at-once).
We seek orthonormal columns in ordinary skew coordinates for
this one tableau, spanning its entire multiplicity space.
Equivariance then extends them to arbitrary second tableaux.

## 2. A collective first step with the correct residue

In skew paths, impose the trivial action of the first $r$ marks.
An orthonormal basis is
$$
    (\nu,w),\qquad \nu/a\text{ horizontal of size }r,\quad
                         w\text{ a standard path of }t/\nu .
$$
Use the positive ordinary symmetric line on $\nu/a$ for an
isometry $J_1$ from these names to full paths. Use the positive
Hecke symmetric line for $J_q$ in the same names. There are
only $s$ letters in $w$. No enumeration of the names is needed.

Take $G$ of [the singleton recurrence](../marks/mark-continuation.md#4-an-ordinary-copy-frame-on-any-skew-diagram)
at $g=4\log(|t|+2)$ and $q=e^{-\pi g}$. Write $K_j$ for the
ordinary sum of swaps of mark $j$ with earlier marks and $Y_j$
for the diagonal total content of box $j$. Its first $r$ steps
take $J_q$ to $J_1 D_0$ with $D_0$ diagonal unitary in $(\nu,w)$.
Indeed at each endpoint $\nu$ the symmetric prefix has one copy.
The remaining steps preserve the ordinary symmetric prefix. Thus
$$
             G J_q=J_1 V D_0,\qquad
 V=\prod_{j=r+1}^{r+s}{}^{\leftarrow}
       E_{\theta'}(x_j)^\dagger\,\Phi_g(-Y_j,K_j)\,E_{\nu'}(y_j).
                                                               \tag{3}
$$
Here $\nu'$ is the total just before step $j$, $y_j$ the new total
content, and $\theta',x_j$ the analogous data on the joint mark
spectrum. The first $r$ intrinsic contents are $0,\ldots,r-1$.
All factors in $V$ act on the small records.

**The first place a shortcut fails.** Computing $K_j$ using just
the $s$ tail letters would give zero at $j=r+1$. Replacing the
whole prefix by its length as a scalar also misses a rotation.
Fix $\rho$ after step $r+1$ and the later suffix. In this block
$$
 K_{r+1}=-I+(r+1)|v\rangle\langle v|,\qquad
 v_x^2=\frac{1}{r+1}\prod_{y\in(\rho/a)\setminus\{x\}}
                       \frac{x-y+1}{x-y}.                      \tag{4}
$$
For a nonhorizontal $\rho/a$ set $v=0$ without evaluating the
product. Otherwise $x$ runs over the removable strip ends and
$v_x$ is nonnegative. Indeed induction from $(r)$ permits
only $(r+1)$ and $(r,1)$, with new contents $r,-1$. The first
projection is the positive symmetric line, with coordinates
given by the [last-box law](../induction/batched-induction.md).
For even $r\ge4$ take $a=(r)$, $\rho=(3r/2,r/2+1)$.
Both squared entries tend to $1/2$. The lost off-diagonal
entry in $K_{r+1}/(r+1)$ tends to $1/2$ too.

For content intervals $[l,u]$ of the nonempty strip rows, the
factor from the row ending at $x$ is its length. Each other row
contributes $(x-l+1)/(x-u)$. There are $O(D)$ intervals by
interlacing, even for a strip of linear length. Reversibly group
by $\rho$ and suffix, replacing the predecessor by the index of
$x$. Ordinary arithmetic on this short list implements the
reflection about $v$, giving a block of (4) at scale $O(r+1)$.
For subsequent marks use
$$
              K_{j+1}=S_j K_j S_j+S_j
$$
with ordinary adjacent swaps $S_j$ within the tail. Expanding
gives one conjugated first block and at most $s-1$ conjugated
swaps. The scale stays $O(m)$ and each query takes
$\widetilde O(\operatorname{poly}(D+k))$ gates.

Shapes are stored as run lengths and the tail as row indices.
Every total or mark shape can be reconstructed in these short
records. For $E_{\nu'}$ one may scan the full shape once per
letter, outside Hamiltonian simulation. For $E_{\theta'}$ read
the joint integer spectra of the tail $K_i$ by phase estimation
at modulus larger than $2m$, compute the phase and uncompute.
The largest evolution time in the phase estimations is bounded
by a constant. For $\Phi_g$ use the logistic-time simulation of
the [singleton recurrence](../marks/mark-continuation.md#4-an-ordinary-copy-frame-on-any-skew-diagram)
with both residues at scale $O(m)$. The diagonal $Y_j$ is
computed entirely on short records at every query. Truncation
length and $g$ are logarithmic, giving
$\widetilde O(m\,\operatorname{poly}(D+k))$ gates in all.
The long row is paid for through this scale, with no inner
linear-time scan per query.

## 3. Dropping the entire prefix phase

Denote by $H$ the coordinate injection taking each copy $e$
to its first endpoint $\nu$ and suffix $w$. There is only one
possible prefix for these names. Its rectification is a row
by interval restriction, so it is the horizontal strip in
increasing column order. Let $Q_0$ be the compressed ordinary
projection to $j_0$ by the last $s$ intrinsic contents. We define
the fixed-tableau columns by
$$
               U=J_1\,\operatorname{polar}(Q_0 V H).
                                                               \tag{5}
$$
In particular there is **no** $D_0$ in this circuit. The cost
of ignoring it is a change of copy convention.

Here are the conditioning and range arguments. Let $C_0^*$ be
the raw fixed skew columns, and $C_0^q$ the fixed Hecke columns
oriented by positive overlap with them. The
[crystal bounds](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
give, for $N=|t|$ and $e_N=8\binom{N+1}2q$,
$$
 \|C_0^q-C_0^*\|\le6e_N,\qquad
 \|J_q H-C_0^*\|\le6e_N .
$$
For the second estimate apply the same result to each $a,(r),\nu$
in direct sum with its suffix. These are positive lines and
the limiting coordinate is precisely the horizontal word. By
the intertwiner identity for $G$, $GC_0^q$ is an orthonormal
frame onto the ordinary fixed-tableau space. Consequently
$J_1 Q_0 V D_0 H$ is within $12e_N$ of that frame.
But $D_0H=H D_e$ for a diagonal unitary $D_e$. Thus the least
singular value in (5) is at least $1-12e_N>3/4$ and the range
fills the required space by equality of dimensions. This also
works at $s=0$, where (5) just uses the positive strip.

For a circuit, keep $a,b,t$ as controls. Expansion of the
horizontal crystal order recovers the raw column to test the
source predicate. One can test rectification by completing
the prefix and performing the split RSK calculation below.
Use the same integer spectral reads as in §2 to implement the
target projection. Singular vector transformation with a constant
cutoff realizes the polar to arbitrary accuracy. Expand $J_1$
only once at the end by
[positive strip preparation](../growth/hook-recursion.md#4-compression-gates-and-verification).
The basis in (5) has no dependence on the accuracy requested
of this circuit.

## 4. General carriers and the choice of child

Attach the first tableau $i$ on $a$. Write $U_e(i,j)$ for the
unique equivariant extension of (5) to arbitrary second tableaux
$j$ of $b$. To supply $j$, prepare a uniform permutation $\pi$
of the second group, act on the parent by $\pi^{-1}$ on the last
$|b|$ letters and Fourier transform the key. On $U_e(i,j)$
orthogonality gives
$$
     \frac{1}{\sqrt{f^b}}\sum_{\ell} U_e(i,\ell)
                                   \otimes |b,j,\ell\rangle ,
                                                               \tag{6}
$$
where $f^b$ is the dimension. Start with $j_0$, replace the
displayed tableau by the supplied $j$ and reverse. The same
display can clear the control $b$ and the unchanged prefix
recovers $a$. To act on the parent, attach a fixed auxiliary
tableau, apply the inverse ordinary hook Fourier circuit,
translate physically and transform back. Both the parent
and the key in (6) have the required hook promise. This costs
$\widetilde O(m\,\operatorname{poly}(D))$.

Use the following conventions to cover all ordered triples.
Fix the classical reference tableaux to row reading throughout.
For a nonempty join choose the child minimizing $h$, preferring
the second in a tie, then use its longer first row or column,
preferring the row. Empty joins are identity.

* If the chosen child comes first, identify its classical labels
  with those for the reversed cut. Evacuate the parent recording
  tableau of the fixed column. The two child tableaux are now
  exchanged and evacuated by the
  [reverse-complement symmetry](../reductions/endpoint-word.md).
  Extract the reversed classical copy by resetting those two
  recordings to their fixed references as below. This is bijective
  since the new child tableaux are prescribed, and evacuation is
  invertible. In ordinary coordinates synthesize in reversed order
  with the two actual child tableaux exchanged, then apply the
  parent permutation taking the blocks back in order, preserving
  order inside each block. This intertwines the required actions.
* For a long column in the second slot, first change the fixed
  classical second tableau to column reading by the binary rule
  below. Transpose its skew tableau. Rectification transposes
  since each slide compares distinct entries, so this gives the
  required row-reading label for the transposed triple. Apply
  the row construction to the transposed diagrams. In ordinary
  coordinates use signed transposition on the two inputs and
  on the output. On a tableau the sign is the parity of its
  entries read row by row. Adjacent swapped tableaux have opposite
  parity and transposition negates their content gap. Hence
  signed transposition intertwines the Young action with its
  sign twist. The two child signs match the restricted parent
  sign. This gives an ordinary intertwiner on the original triple.

For clarity, any change of fixed classical tableaux here uses
$C^*$, the permutation of the binary crystal rule. Given a parent
recording, choose any compatible parent insertion tableau and
invert RSK. Split the word, retaining the value mask and both
child insertion tableaux. Replace the two recordings by the new
ones, invert RSK on the children and reassemble. Forward RSK
returns the desired recording, since the mask and insertion
data fix the parent insertion and copy. This gives both analysis
and synthesis, including the source predicate of §3. All these
RSK operations are quasilinear under the shape cap by the
[Hecke hook circuit](../reductions/hecke-hooks.md) at sufficiently
small $q$ and the [crystal bound](../reductions/hecke-crystal.md),
correcting the known sign. In the forward direction a word
in the classical cap is within $e_N$ of the inverse Hecke
image of its exact signed label. Compare on that whole span
first, then use the promised forward circuit on the latter
image. This avoids assuming the original words lie exactly
in a finite-$q$ sector. Here the accuracy can be increased
independently of the fixed $q$ in (3). To test a raw candidate,
first check tableau legality, sizes and hook bounds. On a legal
parent in the cap, both child shapes are contained in it.
Changing recordings preserves the parent shape. Thus validity
tests need no unrestricted RSK call.

The choice of order and transpose may itself be coherent.
Retain both shape controls through synthesis. Undo the branch
bits while those controls are available. In the original order
apply the group-key display separately to both child subgroups
at their known sizes. Their displayed types equal the retained
shapes by equivariance. Clear the two controls against these
types and reverse both displays. This uses the same cleanup
in every branch.

These prescriptions fix the matrix $\widehat C=C M$ relative to
any ordinary real restriction basis $C$. They only depend on
the ordered triple. They work equally well when a join elsewhere
in the grid has different neighbors, precision or size bounds.

## 5. Assembling the permutation gate

We give two encoders on the same set of **incoming classical
labels** with the four ordinary margin tableaux. A valid label
checks the sizes of the cuts and corners, (1), each tableau and
each fixed skew column. The space has no duplicate names.
A label does not include extra copies of shapes derivable from
other registers.

1. For the incoming encoder realize $U_{\rm bin}^\dagger M$ on
   each of the four masks, where $U_{\rm bin}$ is the ordinary
   induction in [the binary factorization](merge-six.md#1-exact-binary-maps).
   Specifically append two fixed child recordings, synthesize
   their parent recording by $\widehat C$ on this copy label,
   and pair it with the supplied parent insertion. Apply the
   parent inverse ordinary Fourier transform, split the
   permutation into mask and standardized words, then Fourier
   transform those words. Equation (4) of the binary factorization
   recovers the same child recordings and the desired mask and
   child insertions. Clear the fixed recordings. Interchange
   axes for the other orientation. Each corner has now received
   two ordinary indices, so apply its inverse Fourier transform
   and assemble the four physical masks and corner permutations.
   This is $E=\Phi_{\rm in}^\dagger M_{\rm in}$, suppressing
   identity factors on carriers. Shape controls duplicated
   between the two ends of a corner can be erased against each
   other before its inverse transform.
2. For the destination encoder first apply the signed crystal
   permutation $P$ to the incoming labels, with the four carriers
   unchanged. One implementation is the incoming encoder above
   in classical coordinates followed by the outgoing classical
   analysis, using $C^*,F^*$ on both axes and identity copy
   changes. The four classical carriers can be fixed dummies.
   The whole shape returned by RSK has the cap by §1.
   Apply $\widehat C$ to both output forks with the actual
   carriers, followed by the parent inverse ordinary Fourier
   transform. This gives $B=\Phi_{\rm out}^\dagger M_{\rm out}P$.

Every ordinary Fourier call in these encoders is on a promised
input. In particular the child Fourier calls of the first encoder
follow a parent recording restricted to exactly those types.
Complex gauges have the same orientation on both synthesis
indices in this convention. The incoming decoder contributes
their adjoints.

If $D_{\rm lab}$ denotes the valid input projector including
blank work, both encoders have the same range projection $\Pi$
on physical inputs. The [range flag](merge-pulse-bound.md#4-from-promised-encoders-to-a-unitary-on-all-permutations)
uses the inverse incoming encoder, the valid-label predicate and
the encoder again. Apply $B E^\dagger$ controlled by this flag
and erase the flag. The result is
$$
     B D_{\rm lab} E^\dagger+I-\Pi
      = A(M_{\rm out}P M_{\rm in}^\dagger)\Pi+I-\Pi .
$$
No assumption about the action on invalid labels is necessary.
Use public padded sizes, sorted scans, a constant number of
fork and hook calls, and polynomially small local tolerances in
$\epsilon/m$ for the spectral routines. There is bounded nesting
of polars and simulations. The range-flag error is at most ten
times the larger encoder error. This gives (2).

## 6. What grows and what is still missing

Take $s\ge2$, $r\ge s^2$, $\theta\vdash s$, and
$$
 a=(r+s-s(s-1)/2,s-1,s-2,\ldots,1),\quad b=(r,\theta),
 \qquad t=(a_1+r,s,s-1,\ldots,1).
$$
Use $R=S=a$, $\alpha=\beta=b$. Both halves have size $r+s$.
In $t/a$ the first row has length $r$ and the lower $s$ boxes
are in distinct rows and columns, all disjoint from that row.
In an LR filling of content $b$ the top row consists of all the
ones. The remaining lattice words are exactly the standard
tableaux of $\theta$. Thus both outgoing multiplicities are
$f^\theta$ and their joint dimension is $(f^\theta)^2$. Taking
$\theta$ maximizing dimension gives $(f^\theta)^2\ge s!/2^s$
by summing squares and bounding partitions by compositions.
This can exceed every polynomial in $m$ even for $s=\Theta(\log m)$.
No list of the copies occurs in (2).

The [reference calculation](../../../experiments/merge_long_row.py)
includes the scalar $D_0$ for comparison with the full recurrence.
By the [strip phase](merge-charge.md#1-the-identity) and the
binary factorization it is $d_g((r))\exp(i\eta_+(a,\nu))$.
The [tests](../../../tests/test_merge_long_row.py) compare (4)
with full Young generators and (3) with singleton transport.
They also check the polar range and the display (6) in repeated
spaces. These checks use small matrices. A compilation of the full
circuit is still outstanding.

The bound still pays the $O(m)$ simulation scale for each
remaining letter. For example, even when both children have
only two rows of comparable length the second row can cost
linearly many steps. A second collective step would need to
control the coupling of two long strips, including its full
spectrum. The first projection (4) alone cannot accomplish that.
Large Durfee size independently enters through the physical
encoders.
