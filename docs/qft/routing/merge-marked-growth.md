# Physical fork changes for growing diagrams

Take the [two-diagram margins](merge-diagrams.md)
$$
 \begin{array}{cc|c}
     a & b & A+\eta\\
     b & d & A\\ \hline
     A+\theta & A & T
 \end{array},
 \qquad A=(r^p),\quad b=D_r d=(r-d_p,\ldots,r-d_1),
 \qquad |\theta|=|\eta|=k .
$$
Write $L=p+r$, $c=r-p$, $m=2pr+k$ and $q=e^{-\pi g}$.
Letters of a diagram in a sum are identified with their contents,
with multiplicities. Use the [physical fork factors](merge-six.md)
$L^t_{u,v}$ from real Hecke to ordinary LR spaces, and the
[edge phases](merge-marked.md#2-three-facts-about-changing-a-fork)
$E_u(x)$ and $h(x)=\Im\log\Gamma(1+igx)$.

There are two separate reductions.

* On the incoming side, a matrix identity at **all** $g$ moves the
  non-scalar part onto $d\otimes\theta\to a$, a skew problem with
  just $k$ new letters. This includes multiplicities greater than one.
* On the outgoing side a KZ evolution acts directly in the signed
  words of [growing-mark transport](../marks/mark-transport.md).
  The relevant compression loses at most $q^2$ in squared norm
  per added letter, independently of every multiplicity.

The gate estimates use a joint path encoding, including a specified
external tableau, and $g=O(\log(m/\epsilon))$ large enough for
crystalline accuracy. In this encoding each reduction costs
$\widetilde O(\operatorname{poly}(k+1)p(L+k))$. The basis conventions
matter when joining the two results.

## 1. Incoming reduction by a determinant

Let $A_R=(R^p)$ and choose continuous real lines at the ordinary
and Hecke ends, agreeing at $q=1$. Set
$$
 \begin{aligned}
 D_Rx&=(R-x_p,\ldots,R-x_1),\\
 d_R(x)&=\exp\!\left(\frac i2\sum_{u\in D_Rx}
                 [h(R-u)-h(p+u)]\right),\\
 t_{r,\theta}&=L^{A+\theta}_{A,\theta},\qquad
 f(x)=\exp\!\left(-i\sum_{u\in x}h(p+u)\right).
 \end{aligned}
$$
The [rectangular formula](merge-marked.md#2-three-facts-about-changing-a-fork)
and continuity give $L^{A_R}_{x,D_Rx}=d_R(x)=d_R(D_Rx)$.
For $v=\operatorname{ct}(\theta/\theta')$,
$$
       t_{r,\theta}/t_{r,\theta'}
                = E_{A+\theta'}(r+v)/E_{\theta'}(v),
       \qquad t_{r,\varnothing}=1.
$$
Indeed the rotation on $(A,\theta',\square)$ at $A+\theta$
has unique intermediates on both sides by the determinant rule
in $p$ dimensions. The stripped transport is identity, and both
real line comparisons have the same sign by continuity.

Here is the identification of multiplicities in the next formula.
Take $s\ge\theta_1$, $N=r+s$. Couple $(a,b,D_s\theta)$ to $A_N$.
In left order the forced intermediate is $A+\theta$. In right order
it is $D_N a$. Attach the normalized determinant line in each order.
This identifies the incoming fork isometrically with
$b\otimes D_s\theta\to D_N a$. Apply the simultaneous Dynkin
diagram automorphism to identify this with $d\otimes\theta\to a$.
Use this prescription separately in the ordinary and the Hecke
category, with the same real orientations at $g=0$. Then
$$
 \boxed{\displaystyle
 L^{A+\theta}_{a,b}
      =d_r(d)\,t_{r,\theta}\,
           \frac{f(a)}{f(d)f(\theta)}\ L^a_{d,\theta}.}          \tag{1}
$$
In particular the extra phase needs only a diagram sum for the
rectangle and sums over the $k$ additions. No choice of a rare
Hecke branch is required.

### Why the two matrix parts agree

We give the gauge argument since equality of determinants alone
would give no control on the matrices. Use ordinary and quantum
[Schur–Weyl duality in type A](https://www.cambridge.org/core/books/abs/quantum-groups-and-lie-theory/tensor-categories-and-braid-representations/24A5BBC834D1595680F24A9E493CB4AD)
in dimension $p$. One can work in $SU(p)$ and its compact
$q$-deformation, keeping polynomial degree separately. On each
tensor power the Specht spaces are the multiplicity spaces.
Restricting to blocks and applying the two decompositions of the
tensor power identifies the LR embeddings and their changes of
tree with those for tensor products of simples. Degrees disambiguate
all determinant shifts. All ancestors of a target of height at
most $p$ also have height at most $p$.

Grade a diagram $x$ by $R$ with $x\subseteq A_R$ and add grades
under tensor products. The assignment $(x,R)\mapsto D_Rx$ is
monoidal on representation spaces, with new degree $pR-|x|$.
For $SU(p)$ this is the linear pullback by the Dynkin involution.
It sends Dynkin labels to their reversal. For the compact quantum
group it permutes the simple generators $E_i,F_i,K_i$ by $i\mapsto p-i$.
The Cartan matrix and the formulas for coproduct and adjoint are
invariant under that permutation. Thus it preserves real unitary
tree comparisons, with isometries chosen on simple objects.
The ordinary map on the Lie algebra is negative transpose conjugated
by a fixed signed reversal, and preserves the trace form. In a
cross sum $\sum E_{ij}\otimes E_{ji}$ only the central part changes,
by a scalar on fixed factors. Hence the stripped KZ transports in
the [three-group equation](merge-marked.md#2-three-facts-about-changing-a-fork)
also agree. The one-dimensional $p=1$ case uses trivial $SU(1)$
and the degree alone.

Write $\widehat L$ for the fork at the three complementary labels
pulled back in this way. The two families $L$ and $\widehat L$
satisfy identical change-of-tree equations. Specifically at a
rotation the ordinary side changes by the same stripped KZ
transport and ordinary recoupling, the Hecke side by the same
real recoupling. The rotation formula with a cluster as the third
group follows by factoring the two full trees as in the singleton
case. It follows that the ratio of the two full tree maps,
taken on their Hecke side, is independent of tree as an operator
on the abstract Hecke multiplicity space.

In detail there are scalar phases $u_{x,R}$ such that
$$
 \widehat L^{z}_{x,y}
   =\frac{u_{z,R+S}}{u_{x,R}u_{y,S}} L^z_{x,y}
      \quad (x\subseteq A_R,\ y\subseteq A_S).                 \tag{2}
$$
First take words in $G=((1),1)$ and $Z=(\varnothing,1)$.
For any adjacent $G,G$ use a tree joining them first. The ratio
preserves their intermediate, so it commutes with the corresponding
Hecke generator. Trivial factors $Z$ can be moved freely. Indeed
on either side the flip with a trivial factor, or with its
complementary determinant, is scalar in the canonical identifications
of the tensor products. The signs on the ordinary and Hecke sides
agree by continuity of the normalized flip from $q=1$. Thus the
[flip equation](merge-marked.md#2-three-facts-about-changing-a-fork)
makes the ratio unchanged under passing a $Z$ through a factor.
The Hecke action on the multiplicity at fixed $x$ is irreducible.
The ratio is therefore scalar, defining $u_{x,R}$ for $R\ge |x|$.
Splitting the word at a fork proves (2) for such child grades.

For a lower grade attach a block of $n$ extra $Z$'s to raise it
above $|x|$. Define $u_{x,R}$ by (2) for that attachment, whose
fork ratio is itself a scalar on a single line. Extending the
padding by another sufficiently large block gives the same answer
by rebracketing the three factors. Any two adequate paddings
therefore agree. To prove (2) in general, pad both children, apply
the proved identity there, then move both pads to the output.
The tree comparisons cancel and the three padding scalars give
exactly (2).

### Determining the scalar

In the determinant triple defining the identification, the two
intermediate labels are forced, so both KZ residues are scalar.
The tree equation and (2) give, for $M=L^{A+\theta}_{a,b}$,
$$
 M=\frac{d_N(a)}{d_N(A+\theta)}
        \frac{u_{a,N}}{u_{d,r}u_{\theta,s}}\ L^a_{d,\theta}.
$$
Divide the scalar on the right by its value at $d=\varnothing$,
$a=\theta$, which is $t_{r,\theta}$. In the resulting formula
put $\theta=\varnothing$ and $a=d$. Since $M=d_r(d)$ there,
$F(x)=d_R(x)u_{x,R}/u_{\varnothing,R}$ is independent of $R$
for $R\ge x_1$. Substitution gives (1) with $F$ in place of $f$.

It suffices to evaluate $F$ on adding one box. Put
$y=\operatorname{ct}(a/d)$, $\theta=(1)$. Apply the
[rank-one formula](merge-marked.md#3-the-incoming-correction-by-one-rank-one-connection)
with its fixed first diagram $b$ and its second predecessor $d$.
In that formula the $Y$ list consists of addables of $d$ in the
first $p$ rows, and $Z$ consists of the removables of $d$ with
$-p$ included if $d_p=0$. Telescoping along the boundary gives
$$
 2\arg E_d(y)=\sum_{v\in Y}h(y-v)+h(y+p)-\sum_{v\in Z}h(y-v)
$$
in the continuous logarithms. Hence
$\omega(y)=h(p)+2\arg E_d(y)-h(y+p)$. The single-line square
is unchanged on flipping the factors. Taking its continuous root
from $g=0$, using $L^a_{d,(1)}=E_d(y)$ and
$t_{r,(1)}=E_A(r)$, yields
$$
 F(a)/(F(d)F((1)))=\exp(i[h(p)-h(p+y)]).
$$
The grade $r$ here may be as large as needed for each edge.
Multiplication along any growth chain gives $F(x)=f(x)$ times
a phase to the power $|x|$. This phase cancels in (1).

## 2. Implementing the small incoming fork

In the above frames use the [skew preparation](../marks/mark-continuation.md)
on paths $d\nearrow a$. At step $j$ change
$((d,\text{earlier marks}),j)$ to $(d,(\text{earlier marks},j))$.
The stripped equation has residues
$$
       -\operatorname{ct}_j,\qquad
       J_j=\sum_{i<j}(i\ j)
$$
up to scalars on fixed old child and total types. The first
content is diagonal on the path. The second sum acts on marks
only, by the skew Young action. Earlier mark JM readings commute
with both residues. The scalar shifts disappear because the
regularization removes both endpoint powers.

More explicitly, use as input the skew Hecke paths on the left
comb. Multiply by $\prod_j E_{d_{j-1}}(\operatorname{ct}_j)$
with $d_{j-1}$ the path prefix. Apply the ordinary stripped
evolutions in increasing $j$. Divide by the successive edge
phases of the marked tableau, read on the right via its ordinary
commuting $J_j$. By the tree equation this realizes the Hecke
restriction to mark type and tableau, followed by $L^a_{d,\theta}$
on each copy, in the ordinary skew space. The real Hecke
restriction can be replaced in the input convention by its
positive crystal permutation to error $O(e_m)$ by
[the uniform restriction estimate](merge-six.md#3-making-all-the-deformed-labels-classical-at-once).
For example one can use the skew standard words rectifying to a
fixed recording of $\theta$. This requires no matrix synthesis
on the full LR dimension.

## 3. Matching the incoming crystal coordinates

For the physical ordered fork $a,b$ the classical label in
[the two-diagram computation](merge-diagrams.md#2-the-two-independent-boundary-chains)
is a companion $B$. We describe conversion from the skew words of §2
without assuming that an arbitrary isometry of LR spaces preserves
those labels.

Take $s=k$ in §1. Use the ordinary and quantum Dynkin involutions
with highest vectors sent to highest vectors. The defining letter
goes to the column of height $p-1$. An addition in row $i$ of a
path $d\nearrow a$ becomes a vertical strip in $D_r d\nearrow
D_{r+k}a$ adding once in every row **except** $p+1-i$.
For $p=1$ all labels are unique and the conversions can be skipped.

The crystal images of these column steps have positive coefficients
in increasing row order. Indeed the Dynkin map takes the highest
vector of the defining representation to the highest column,
and successive simple lowerings give the increasing wedge missing
$p+1-i$ with positive sign. At $q=1$ the highest coefficient of
the original step at the old highest vector and $e_i$ is positive.
The same coefficient of the transformed step with this increasing
wedge is positive. To see the sign in fundamental path coordinates,
expand the wedge on the increasing tensor word. At each cut the
weight on that word is dominant and is the largest possible
prefix shape among the allowed orders of the specified boxes.
Thus only the increasing order contributes to this coefficient.
Its single-step coefficients are positive. Along $q>0$ the
[alternating strip ratios](../reductions/hecke-hooks.md#1-signed-parabolic-restriction)
keep this coordinate nonzero and select it in the crystal limit.
The same argument applies to the mark tableau starting from the
empty diagram. Equivalently, expand the tree with a column at
each leaf before or after coupling the marks. Both expansions
use the same Dynkin map on the fundamental word. Intermediate
simple-object isometries cancel.

Use the following algorithm.

1. Start a tableau $Y$ with the standardized lowest tableau of
   $b$ in the alphabet $1,\ldots,p$. In each column of height $h$
   it uses $p-h+1,\ldots,p$. Append the $k$ indicated vertical
   strips in increasing row order. The final shape is $D_{r+k}a$.
2. For $0\le v\le p$ let $R_v$ be the rectification shape after
   omitting the initial $b$ entries through letter group $v$.
   The boundary of the physical incoming fork is
   $Z(0,v)=D_{r+k}R_v$. To see this, in the right determinant
   tree of §1 the suffix after $a$ rectifies to $Y$. In the whole
   rectangle the suffix after any further cut rectifies to the
   complement of the prefix, by the determinant restriction rule.
   Rectifying a suffix of $Y$ gives this same shape by interval
   restriction. In the left determinant tree the first two factors
   give exactly the desired recording extending $a$ by that $b$.
3. Read the rows of $B$ by differencing the boundary
   [formula (2)](merge-diagrams.md#2-the-two-independent-boundary-chains).
   These operations use the chosen standard tableau of $\theta$
   on the external marks. It remains fixed in the conversion.

Here and below comparisons of crystal labels refer to positive
permutation limits. To get a uniform estimate at positive $q$,
expand the two determinant trees including their column leaves.
Each tree has $O(k+1)$ nontrivial binary restrictions when these
columns are treated as atomic. Every layer is a direct sum of
isometries. The [uniform estimate](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
bounds the difference from its crystal permutation by
$O((k+1)e_{p(r+k)})$ in operator norm. This also bounds the
errors of the column embeddings, since the alternating lines
are column restrictions with fixed internal tableau. The
Dynkin transformation itself is used as an exact identification
of the two trees, without a numerical evaluation. The ordinary
line signs are addressed below.

### Computing the cuts

After removal through $v$ the part of $b$ alone rectifies to
$(b_1,\ldots,b_{p-v})$. Indeed truncating its lowest columns
retains their last $\min(h,p-v)$ entries. The rectified tableau
is lowest on the remaining alphabet, since lowering signatures
there are unchanged. Thus each removal of a letter group from
the current rectification leaves a known horizontal strip of
holes at the outside of the $b$ part. Slide it through the $k$
remaining vertical strips one at a time. This gives all $R_v$
using $O((k+1)p^2)$ row operations.

For clarity, consider a horizontal step $\lambda\to\mu$ and
a vertical step $\mu\to\nu$ missing row $j$. On exchanging
them the first step is vertical and misses row
$$
      j'=\min\{i\ge j:\nu_{i+1}\le\lambda_i\},
      \qquad \nu_{p+1}=0 .
$$
Here one switches the *standardizations* by jeu de taquin.
Process the horizontal holes from right to left, hence from
upper rows to lower ones. If the right and lower neighbors are
both vertical entries, the right one is earlier. In each row
above $j$ the right entry therefore moves to the leftmost hole,
if any, and the subsequent holes in that row also meet the
right entry first. After each right move the hole is at column
at least $\lambda_i+2$, while $\nu_{i+1}\le\lambda_i+1$
by interlacing.
At a row lacking its vertical entry, a lower entry can move
up precisely if $\nu_{i+1}=\lambda_i+1$. Indeed it is at most
that far right, so only the leftmost hole can meet it.
If the missing entry came from the previous upward move, the
hole at $\mu_i+1$ is processed first, giving the same test.
A successful move passes the missing row down one, and otherwise
it stays. This proves the formula including empty strips.
The use of successive switches follows by restricting each slide
to the prefix ending at the next strip. The paths of horizontal
holes remain in right-to-left order, since successive slides of
the smaller columns are strictly to the left in every shared row
(the right neighbor is used first on equal semistandard values).
Equivalently this is ordinary switching of one horizontal strip
past the standardized vertical strips.

For inversion start from $R_p$ and the column path of the specified
$\theta$ tableau under the Dynkin involution. The boundary gives
the horizontal steps at the far end. Switch back through the
columns in reverse order. Complementing the three shapes in
a common rectangle and reversing the chain turns this inverse
switch into the same operation, since it reverses the slide
with reversed entries. This recovers all the original missing
rows, hence the input skew word. A row scan for each switch
suffices in either direction. The reversible circuit computes
each output and clears the input by the reverse conversion.

### In fact the row word itself suffices

Choose row reading for the $\theta$ tableau. Standardize the LR
filling of $a/d$ by increasing letter, and within a letter by
increasing column. The step rows $i_1,\ldots,i_k$ then run through
each row of $B$ in reverse order, from the top row down. This is
a skew standard path rectifying to row reading of $\theta$.
Indeed the LR lattice condition rectifies the semistandard filling
to the highest tableau and standardization commutes with
rectification. The calculation above sends **this very path** to $B$.

Here is a verification. At prefix $j$ put $a^{(j)}=d+\sum_{l\le j}e_{i_l}$
and $W_j=i_j\cdots i_1$. Let $M_v^{(j)}$ be the insertion shape
of $W_j$ restricted to letters at most $v$. Define $Z_v^{(j)}$ by
complementing the remaining shape after $v$ groups have been
removed from the tableau with $j$ columns appended, using width
$r+j$. We claim
$$
 Z_v^{(j)}=(r+M^{(j)}_{v,1},\ldots,r+M^{(j)}_{v,v},
                 a^{(j)}_{v+1},\ldots,a^{(j)}_p).
$$
The initial row $v=0$ and column $j=0$ are immediate. At fixed
$j$ follow the added box as $v$ increases. By complementing the
switch rule, if its old row was $t$, its new row is
$$
   \max\{h\le t:(Z_{v-1}^{(j)})_{h-1}>(Z_v^{(j-1)})_h\},
   \qquad (Z_{v-1}^{(j)})_0=+\infty .
$$
For $i_j>v$ it stays at $i_j$ by legality of the path. Otherwise
this is column insertion of the prepended letter $i_j$ into the
old restricted tableau. In detail let
$\alpha=M_{v-1}^{(j-1)}$, $\beta=M_v^{(j-1)}$.
For $i_j<v$ the insertion restricted to $v-1$ ends at the new
box in row $t$. For $i_j=v$ start with $t=v$, the virtual row
below the smaller alphabet. In the first case the extra entry
$v$, if displaced, starts in column $\alpha_t+1$. In the second
case insert $v$ in column one. The horizontal $v$ strip occupies
the intervals $(\alpha_h,\beta_h]$. Column insertion of $v$
passes right through every consecutive occupied column and stops
at the first unused column. The stopping row is therefore the
first $h$ going upward from $t$ with $\alpha_{h-1}>\beta_h$,
precisely the displayed rule. This proves the induction.
Finally $W_k$ is the bottom-up row word of $B$, giving the
required boundary at every $v$.

### Ordinary and real line signs

Use the [positive bend](../marks/box-walk.md#phase-choices) and
write $n(x)=\sum_i(i-1)x_i$. In ordinary coordinates the identification
of §1 agrees up to a sign with bending $b$ to $d$ and using the
ordinary path $d\nearrow a$. The sign is common to both axes,
even for $\theta\ne\eta$. The following details check this when
the determinant lines at the Hecke end have the positive
crystal convention.

* In real coordinates identify $D_R x$ with
  $\det^R\otimes Q_x^*$ using highest vector
  $\det^R\otimes(w_0h_x)^*$. The linear Dynkin isometry from $Q_x$
  takes a real vector to its dual after applying the signed reversal
  $e_i\mapsto(-1)^{i-1}e_{p+1-i}$, times $(-1)^{n(x)}$ to match
  highest vectors. Equivariance cancels the simultaneous signed
  reversals in a three-leg tensor. This leaves the exponent
  $n(a)+n(d)+n(\theta)$ relative to direct bending.
* At a determinant $A_N$ with ordered factors $x,y=D_Nx$ the
  real cup with the preceding dual convention differs from the
  crystal-positive determinant line by
  $(-1)^{n(A_N)+n(y)}$. To see this, in the full rectangular
  path basis complement a path from $x$ to $A_N$, reversing its
  order. The path on $y$ intertwines the reversed suffix Hecke
  generators exactly, since the axial differences are preserved
  and the off-diagonals are positive. Thus the normalized longest
  element on $y$ followed by path complementation gives a
  continuous determinant restriction. Its crystal sign is
  $(-1)^{n(y)}$ by the
  [reversal calculation](merge-marked.md#2-three-facts-about-changing-a-fork).
  At the ordinary end, bend the successive singletons in reverse
  order. Each bend is positive, and the starting identification
  of $D_N A_N$ with the trivial representation contributes
  $\det(w_0)^N=(-1)^{n(A_N)}$. This proves the comparison.
* For the two determinant lines the net additional exponent is
  $n(D_Na)+n(D_k\theta)$. Since
  $n(D_k\theta)=k\binom p2-(p-1)k+n(\theta)$, the sum with the
  Dynkin exponent is independent of $\theta$. The determinant
  translations on the $\theta$ leg use the canonical highest
  vector, with no reversal. Consequently the two incoming signs
  cancel. The unmarked determinant edge occurs twice as well.

The compact crossed circuit uses paths $D_ra\nearrow b$ rather
than $d\nearrow a$. Reverse and complement the path, then undo
the reversed mark order by the ordinary longest permutation
on the $k$ marks, implemented by Young swaps. This is repeated
positive single-letter bending. A double-dual identification
may contribute the same $\det(w_0)^r$ on each axis, which cancels.

## 4. Outgoing evolution on signed words

First use order $(A,A+\theta)$, marking the second rectangle.
Start with two rectangles and $k$ singleton letters at a fixed
$T=(r+a_1,\ldots,r+a_p,b)$. The rectangular predecessor
$\nu_d=(r+d_1,\ldots,r+d_p,b)$ and the top paths from it to
$T$ are as in [the multiplicity count](../marks/mark-transport.md#1-a-space-containing-every-copy).
The top paths have exactly the rows of $d\nearrow a$.
For the proof, allow every rectangular predecessor and every
signed path to $T$. Let $S_i$ be the adjacent singleton swaps.

At step $j$ write
$$
 X=J_{\text{marked rectangle and earlier marks}}(j),\qquad
 Y=J_{\text{unmarked rectangle}}(j),\qquad
 Z_j=X+Y-c,\qquad H_j=X+p .
$$
With the old restrictions $H_i>0$ for $i<j$, $H_j$ has spectrum
zero and positive integers at most $L+j-1$. The latter are
$L+\operatorname{ct}(\zeta/\zeta')$ on allowed marked additions.
$Z_j$ is diagonal, the total added content minus $c$.
Its positive part selects exactly the top paths at this step.
Both residues commute with the old restrictions and with the
suffix total path. In the tree equation the first residue is
$-Z_j$ up to a scalar by the total-content identity, and the
second is $H_j$ up to a scalar. Thus apply
$$
                       U_j=\Phi(-Z_j,H_j).
$$

### Uniform compression

On the old restricted space, $H_j-Z_j=r-Y$ has spectrum in
$\{0,L\}$. Put $s_0=2\pi g$. By the
[monodromy argument](merge-marked.md#a-uniform-bound-from-monodromy)
the positive matrix
$$
   e^{-s_0Z_j/2} U_j^\dagger e^{s_0H_j} U_j e^{-s_0Z_j/2}
$$
has eigenvalues those of $e^{s_0(H_j-Z_j)}$. In particular it
is at least identity. Congruence and inversion give
$U_j^\dagger e^{-s_0H_j}U_j\preceq e^{-s_0Z_j}$.
Writing $P_0$ for the kernel of $H_j$, use
$$
 e^{-s_0 H_j}\succeq P_0+e^{-s_0(L+j-1)}(I-P_0).
$$
Compress on $Z_j>0$. The block of $U_j$ from $Z_j>0$ to $H_j>0$
is square by the top-path count at the current total. It satisfies
$$
 \boxed{\displaystyle
 \sigma_{\min}^2\ \ge\
 \frac{1-e^{-s_0}}{1-e^{-s_0(L+j-1)}}\
 \ge\max\{1/(L+j-1),1-q^2\}.}                                  \tag{3}
$$
The first bound has its continuous meaning at $g=0$.
In particular the amplitude outside the allowed target is at
most $q$. There is no product of small overlaps in this bound.

### Which operator is computed

Start in the top paths, multiply by the total edge phases
$\prod_j E_{T_{j-1}}(u_j)$ with $u_j=c+Z_j$ along the word,
and apply the $U_j$ in order. Divide by the edge phases
$\prod_j E_{A+\zeta_{j-1}}(r+\operatorname{ct}(\zeta_j/\zeta_{j-1}))$
on the right marked path. These are readable from the $H_j$.
No projection need be carried out during the evolutions.
In comparing with the ideal valid spaces each omitted leakage
has norm at most $q$ by (3). On invalid final spectra extend the
phase by one.

By the tree equation the result, multiplied by $L^{\nu_d}_{A,A}$,
is the Hecke restriction from the left paths to the right tree,
followed by the desired ordinary-output fork $L^T_{A,A+\theta}$
on the marked block. In the crystal convention this Hecke
restriction is a positive permutation up to $O((k+1)e_m)$.
Indeed expand both trees by the binary restriction estimate,
with fixed rectangle tableaux. By (3) the limiting permutation
maps the selected paths into valid marked paths, and the
dimensions agree. This also follows directly by reading the
common full recording tableau. At finite $g$ the uniform
error estimate applies on superpositions of all types and copies.
The initial line is needed twice, and its square is the exact
[scalar (5)](merge-marked.md#4-two-outgoing-copies-from-at-most-four-channels)
at $\nu_d$.

### Implementation without decomposing a large multiplicity

Represent the whole signed path by its $k$ contents and $T$.
Reversing the removals determines every row and the starting
rectangular predecessor. The swaps $S_i$ are two-term Young
matrices. Use [the reflection formula](../marks/mark-transport.md#6-recovering-ordinary-external-types-and-lr-copies)
for $H_1$ in the gauge positive for the marked rectangle,
and $H_{i+1}=S_i H_i S_i+S_i$. Thus $H_j$ is a sum of the
conjugated $H_1$ and $j-1$ transpositions. It has a unitary
linear-combination encoding with normalization $O(L+k)$ on
the **entire** space, including invalid prefix paths. The first
term uses $H_1/L$ a projector, hence the average of identity and
a reflection. Either a diagonal content query or a controlled
term of this sum costs $\widetilde O(\operatorname{poly}(k+1)p)$
by reversible row scans. The sign freedom at $\nu_d$ cancels
between the two axes.

For later ordinary crossing use the same signed words to undo
the real $V_k$ of [the ordinary transport](../marks/mark-transport.md).
At step $j$ its local polar is that of
$$
      \sqrt{H_j}\ \iota_{Z_j>0}\ (L+Z_j)^{-1/2}
$$
on the old valid space, with singular values at least
$1/\sqrt{j+1}$ before taking the polar. Read all the required
integer $H_i$ by phase estimation on a grid wider than twice
their spectral range, with the exact grid phases for the ideal
simulation. The total simulated time per reading is bounded by
a constant. This tests previous validity directly and allows
a controlled amplitude $\sqrt{(H_j)_+/(L+k)}$ and a diagonal
amplitude $\sqrt{L/(L+Z_j)}$ on the source. The extra normalization
loss is at most $\sqrt{(L+k)/L}$. Singular vector transformation
therefore implements each inverse local polar with
$\widetilde O(\operatorname{poly}(k+1))$ calls.
Taking them in descending order leaves precisely the top-word
coordinates expected by the reducible ordinary crossed circuit.
In particular no inverse polar calls a previous polar as an oracle.

## 5. Outgoing flip and the same skew word

The physical order is $H,A$ with $H=A+\theta$. Use
[flip equivariance](merge-marked.md#2-three-facts-about-changing-a-fork)
to start the evolution in §4 in order $A,H$ and flip back at its
ordinary end. The Hecke exchange in the crystal is evacuation on
the whole recording and both children, times
$(-1)^{n(T)-n(H)-n(A)}$. The operator estimate for the longest
element in the flip proof is on the whole Specht space. Together
with the positive binary restrictions it therefore applies to
all copies, including multiplicities. The ordinary flip merely
renames the two rectangles in the signed-word construction if
the positive gauge always uses the marked one. The starting
rectangular exchange sign occurs twice.

In the flipped crystal recording choose the $H$ tableau to be
row-reading $A$ followed by row-reading $\theta$ translated right by
$r$. Then **the final $k$ rows of additions in the full recording
are exactly $i_1,\ldots,i_k$ of §3**. Thus the path already
computed at the incoming end provides the selected top path for
the outgoing evolution.

Here is a proof. Use in the original $H$ the evacuation of that
chosen tableau. It is the evacuation of row-reading $\theta$ followed
by a shifted row-reading $A$. Indeed evacuating its first $k$ entries
exits $\theta$ in reverse row-reading order, and each slide continues
horizontally through the shifted row of $A$, whose entries precede
those in lower rows. The remaining row-reading rectangle is fixed
by evacuation. The second original child uses row reading of $A$.
Its successive groups are horizontal strips with boundaries $Z(u,p)$
from [the two-diagram formula (4)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal).
These latter boundaries are independent of the chosen recording
inside $H$.

Take $W$ the bottom-up row word of $B$, with first letter
$i=i_k$ in its bottom row $\ell$. Write $W'$ for this word
with the first letter removed. Let $M_u$ and $M'_u$ be the
insertion shapes of $W,W'$ restricted to $[u,p]$, and for $u\le i$
write $r_u$ for the row of $M_u/M'_u$. Then
$$
 r_1=\ell,\qquad r_i=1,\qquad
 r_{u+1}=\begin{cases}
 r_u-1 &(M_u)_{r_u}>(M_{u+1})_{r_u},\\
 r_u &\text{otherwise}
 \end{cases}\quad (u<i).
$$
For the proof reverse and complement the alphabet and word together,
which preserves insertion shape. The removed letter is now appended
by row insertion at the end. In going from the restriction at $u+1$
to that at $u$, one admits a new largest alphabet symbol. Insertion
of the appended letter follows the same bumps on the smaller
letters, then either ends in the old row, or bumps the new largest
symbol to the next row. In the former case the final row length
there is unchanged between the two insertions. In the latter it
increases in the new ending row. At $u=i$ the appended letter is
itself largest. At $u=1$ use the shapes of the row words of $B$
and its bottom row shortened on the left. Equivalently, after
reversal and complementation use the row word of the rotated skew
tableau. To justify the first equality directly, deleting the
first letter of the bottom row and shifting its remaining entries
left preserves column strictness, since the shifted entries are
weakly larger than before. The row word is now $W'$.

In the first evacuation slide, the hole exits $H$ in row $\ell$.
At each subsequent standardized horizontal strip $u$, a hole at
a removable row $h$ of $Z(u-1,p)$ moves down precisely when
$$
                  Z_{h+1}(u,p)=Z_h(u-1,p).
$$
Indeed the lower entry if present is earlier than the one on the
right, by increasing-column standardization. Otherwise the hole
moves along its own row. Interlacing prevents a second downward
move in this strip. The middle band in the boundary formula now
gives $h=u-1+r_u$ before strip $u\le i$. The comparison is equality
exactly when $(M_u)_{r_u}=(M_{u+1})_{r_u}$, taking $M_{p+1}$
empty. This is the recurrence just proved. At $u=i$ equality
fails because removing the first $i$ decreases the first row
and $M_{i+1}$ is contained in $M'_i$. Thus the hole stays in
row $i$. For $u>i$ the comparison fails because $a_i>a_{i+1}$,
as $i$ is the last row of a legal addition. At every cut these
are exactly the changes in the boundary formula on replacing
$B$ by the shortened tableau and $a$ by $a-e_i$. The slide
therefore outputs row $i_k$ and leaves the same problem with
one fewer mark. Iterating and reversing the list proves the claim.

Finally the initial prefix after the flip consists of two
rectangles, and its total is exactly $\nu_d$ by the removed rows.
Thus the copy convention used in §4 agrees with the incoming
one without a further LR transformation.

## 6. Assembly, cost and scope

In the paired corner coordinates of
[ordinary growing-mark transport](../marks/mark-transport.md)
use the ordinary path space with a specified row-reading tableau
on each external mark family. These are subspaces of the direct
sums over all types, with the Young swaps acting on the short paths.
The physical carrier registers are spectators. No conversion
from the dense pivot-based LR convention is assumed.
For explicit computational copy labels one may prepend the
[fixed skew preparation](../marks/mark-continuation.md#4-an-ordinary-copy-frame-on-any-skew-diagram)
at its fixed coupling $4\log(|a|+2)$ on each corner path,
including the order conversion to bent steps. Append its inverse
on the resulting corner labels. These are changes of coordinates
on the input and output of $J$. Their coupling is independent
of the actual scattering strength $g$. The intermediate rotations
in steps 1 and 3 below always use $g$.

1. Bend the two ordinary paths to $d\nearrow a$ as in §3. Apply
   the inverses of the skew circuits in §2. The result in the
   crystal approximation consists of the two standardized skew
   words. Use $T=(r+a_1,\ldots,r+a_p,b)$ and keep both row words.
2. Put
   $$
     P_\theta=d_r(d)t_{r,\theta}\frac{f(a)}{f(d)f(\theta)}
   $$
   and analogously for $\eta$. Apply the scalar
   $$
      (-1)^{n(T)+n(a)+n(d)}
       \frac{(L^{\nu_d}_{A,A})^2}
            {d_r(d)^2 P_\theta P_\eta}.
   $$
   The denominator accounts for the four incoming forks.
   The sign combines the crossed crystal sign with the two Hecke
   flips in §5. The numerator restores the two starting lines of §4.
3. Run the outgoing circuits of §4 on the top paths. In the
   ordinary order use the first rectangle as the marked one.
   Undo both $V_k$'s and apply the ordinary inverse crossed
   circuit in its reducible top-word encoding. This ends in the
   original compact corner space.

This is an implementation of the
[six-factor identity](merge-six.md) with the real Hecke comparisons
replaced by their crystal limits. In the ideal ordinary circuit
the intermediate word encoding need not separate a mark type
by a new circuit. The preceding fork evolution already places
the vector in the required subspace. This is why the exponential
copy-basis synthesis can be omitted. In step 1 the original
corner shapes determine the new total and are recoverable from
it. No extra copy of a predecessor is retained across the last
ordinary transformation.

For the cost, use the logistic clock
$z=(1+e^{-t})^{-1}$ and the two endpoint references as in the
[constant-dimensional estimate](merge-marked.md#5-cost-and-checks).
The generator is $g[(1-z)V-zW]$ with normalization
$O(g(L+k))$, and an interval of length
$O(\log((2+g(L+k))/\delta))$ suffices for error $\delta$.
The [truncated Dyson implementation](square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost)
uses $\widetilde O(1+g(L+k))$ controlled calls to the two
encodings and the logistic coefficient, including simulation
of the constant references. The same estimate with $g=1$ covers
the integer readings in §4. Each call uses
$\widetilde O(\operatorname{poly}(k+1)p)$ gates, also for §2
where a transposition is a product of $O(k)$ Young swaps.
The edge sums telescope along rows. The rectangular phases and
the scalar at $\nu_d$ use the
[one-particle evaluations](merge-marked.md#5-cost-and-checks).
All computations on the classical parameters may be performed
coherently with fixed length bounds.

The sum of the comparison errors is
$O((k+1)(e_m+e_{p(r+k)}+q))$ in operator norm plus the allocated
circuit precision. In particular $p(r+k)$ is polynomial in $m$,
and $g=C\log(m/\epsilon)$ with sufficiently large constant $C$
suffices. This gives the proposed clean gate bound
$$
          \boxed{\widetilde O\big(\operatorname{poly}(k+1)
                                  p(L+k)\big)}
$$
for this physical cell. It is quasilinear for $p=O(r)$ and
polylogarithmic $k$. This is a circuit derivation. It does not
bound a third independently growing margin, the cost of loading
generic physical permutations, or the unrestricted QFT exponent.
At fixed coupling (1) and (3) still hold, but substituting the
crystal permutation for the real Hecke comparison is no longer
justified by this error estimate.

## 7. Checking a genuinely repeated block

The [small signed-word calculation](../../../experiments/merge_marked_growth.py)
forms the map $D$ on one axis by composing the inverse skew
rotation of §2 and the top inclusion with the outgoing evolution
of §4, including its two sets of edge phases. Project onto the
final legal space. Omit the common scalar factors of §6 for now.

There is an exact diagnostic at finite $g$. The **compressed** map
$D$ intertwines the ordinary $S_k$ actions. Indeed, in the
Hecke-to-ordinary tree comparisons, decompose the $k$ marks into
their type, copy and tableau before applying the last forks. In
the right marked tree, coupling $A$ to the type within the first
$p$ rows is unique, and translating the tableau by $r$ preserves
all its axial differences. Thus on the valid summands the right
Hecke action is the usual Hecke action on the mark tableau. On
the left, inclusion of all top paths also intertwines that action,
since all contents are translated together. The skew change on
the input converts its ordinary external Young action to precisely
these Hecke matrices, in the following sense. In the coupled
tableau basis replace the ordinary generators by the real Hecke
generators on the same tableaux. Both fork matrices commute with
these replacements because they act on the copy factors alone.
The middle Hecke tree change intertwines the Hecke actions and
the legal projection selects whole mark types and copies. Thus
the composite is identity on each tableau factor by Schur's
lemma. Restoring ordinary generators proves the assertion. At
small coupling $D$ can have singular values substantially below
one. This is a diagnostic of symmetry, without assuming crystalline
accuracy.

The [component tests](../../../tests/test_merge_marked_growth.py)
also compare the symmetric line of this construction with the
[independent scalar solution](merge-strip-quantum.md), a vertical
line with rank-one Pieri transport, and the two classical word
identifications with separate insertion and evacuation algorithms.
For $p=2,r=1,\theta=\eta=(2,1)$ the norm differences between the
full seven-letter radial calculation of $XJ$ and the phased
permutation using the normalized matched lines were $0.8173$,
$0.03261$ and $8.34\cdot10^{-5}$ at $g=0.21,1.2,3.1$.
For unequal $(2,1)$ and $(3)$ at $p=r=2$ we compare squared
entries to remove the independent real line signs.

**A test with two copies on each axis.** Take $p=3,r=2$ and
$\theta=\eta=(2,1)$. Then $m=15$. Choose $a=(3,2,1)$ and
$d=(2,1)$, hence $T=(5,4,3,2,1)$. Each of the two marked forks
admits two copies. The [independent calculation](../../../experiments/merge_marked_radial.py)
uses all 31 channels at these margins. It contracts the ordinary
four-leaf overlaps by sparse adjacent swaps in skew Specht
spaces, then integrates the radial equation with the hit counts
and the full central swap matrix. The largest skew interval in
the contraction has 101376 paths. The measured orthogonality
defect of $X$ was below $10^{-14}$.

Let $B$ be the $4\times4$ block of this direct $XJ$ from the
selected corners to $T$. For the prediction take the polar of
$D$ on the two copies at a fixed tableau, tensor it with itself
and restore the scalar of §6. This polar removes the small norm
loss of the finite-coupling test. Since the compared real bases
need not agree, compare the eigenvalues of $B^{\mathsf T}B$
with their predicted counterparts. Independent orthogonal basis
changes on the two ends leave this spectrum invariant. For the
rectangular matrix of predicted columns the transpose product
can be taken in the ambient real signed basis.

| $g$ | Norm leaking from these four inputs to other totals | Largest paired eigenvalue difference |
|---:|---:|---:|
| 0.4 | 0.43131 | 0.17253 |
| 1.2 | 0.03263 | 0.001053 |
| 2.4 | $7.52\cdot10^{-4}$ | $5.33\cdot10^{-7}$ |
| 3.1 | $8.34\cdot10^{-5}$ | $7.80\cdot10^{-9}$ |

A simpler proposal fails even where the total shape is already
very predictable. At $g=1.2$ two of the measured eigenvalues are
approximately $1$ and $-0.951315+0.304804i$. For any real
orthogonal $O$ and phase $z$,
$$
  2\|B-zO\|\ \ge\ \|B^{\mathsf T}B-z^2 I\|
       \ \ge\ \tfrac12\operatorname{diam}\sigma(B^{\mathsf T}B).
$$
Thus the measured data suggest a distance of at least $0.49$
from **every** single phase times a real orthogonal map.
Getting the shape right leaves a substantial complex rotation.
This numerical observation concerns the prescribed scattering,
and is compatible with [changing the whole grid](merge-telescope.md).
The [regression test](../../../tests/test_merge_marked_radial.py)
checks the spectrum at $g=1.2$. These comparisons do not verify
all matrix entries in a common basis or certify finite-precision
gate counts.
