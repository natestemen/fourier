# Both content operators on a colored matching

The two slot actions extend to operators resolving **all** the path
labels of the [joint descent](joint-seed.md). They have a recursion
on colored permutations using only relabeling and matrix functions.
The first content is a compression of a reflection. Its discarded
block skips a level, and the off-diagonal block gives the actual
inverse growth row with its phases for every interior pivot content.
Two choices of frame cover the extreme contents with constant success.
The last statement is a query reduction for a row. An efficient
simultaneous circuit for all rows remains open.

## 1. The operators

Use singleton steps, a common anchor $\mu$, and $m>0$ slots on each side.
Let $W_{\mu,m}$ be the isometry from path pairs $\mu\to\lambda$
to colored permutations obtained by inverting an open grid, coloring its
hits $0$, reversing and complementing both surviving chains, and
incrementing the colors from the recursive call. Use the minimal frame
at each pass. The empty anchor does the closed inverse with color $0$.
Always name a match by its original V and H slots. The
[cut lemma](../hexagon/grid.tex) gives the two equivariances. Under
reversal and complementation an adjacent generator still has the same
matrix since successive contents $p,q$ turn into $c-q,c-p$ for a
common $c$. On the colored side the V action permutes the records
and the H action permutes the partner names.

Let $X$ be the first V content transported through $W$. For the empty
anchor set $X=0$. For a nonempty anchor put
$$
 a=\mu_1,\quad r=\ell(\mu),\quad c=a-r,\quad
 \nu=\mu^*,\qquad h(t)=\sqrt{(a-t)(r+t)}.
$$
Here $*$ is rotated complement in width $a$ and height $r$.
Notice $h(c-t)=h(t)$.

Fix all color-zero hits away from the pivot V slot $1$. This leaves
$n$ V and $n$ H names, counting the pivot. Split into $D$ where the
pivot hits at color zero and $S$ where it survives.

* On $S$, decrement all remaining colors. The result is a child
  matching with the pivot **last** in V order. Write $Y$ for the
  last child V content. On a labeled pivot $b$ this is the child
  first content conjugated to $b$, plus all V swaps of $b$ with
  another one of these $n$ slots.
* To identify $D$ with a subspace $P$ of the same child register,
  first change the pivot color from $0$ to $1$, then do the same
  decrement. Thus $P$ means child pivot color zero. Write $Q=I-P$.

With $D$ identified with $P$, the recursion is
$$
 X=
 \begin{pmatrix}
      PYP & P h(Y)\\
      h(Y)P & cI-Y
 \end{pmatrix}_{P\oplus I}.
 \tag{1}
$$
One Hermitian extension to the entire matching space uses
$\sqrt{\max(0,(a-t)(r+t))}$ at each level. No claim about the
spectrum or commutation on the orthogonal complement is needed.

If $V_{ij}$ exchanges V names and $V_{ii}=I$, the transported
contents on the image are
$$
 J_i^V=V_{1i} X V_{1i}^\dagger+\sum_{j<i}V_{ji},
 \qquad J_i^H=\mathrm{flip}\ J_i^V\ \mathrm{flip}^{-1}.
 \tag{2}
$$
The flip exchanges the ends of every colored edge. Indeed the
first term in $J_i^V$ exchanges slot $i$ against the anchor letters
and the second against the earlier added letters. This is the usual
Young--Jucys--Murphy identity after adjoining fixed standard
prefixes. Every joint eigenspace on the image is one dimensional,
since each next content specifies a unique addable box. Reading
these eigenvalues would still leave the eigenvector and its phase
to be handled coherently.

## 2. Proof of the recursion

Undo all V rows except the pivot first. Suppress their fixed hits,
their remaining V chain from a shape $\rho$ to $\mu$, and their flat
steps. This leaves one row of $n=|\mu|-|\rho|+1$ H slots. Its outgoing
H chain goes from $\rho$ to $\mu+x$ for an addable content $x$ of
$\mu$. The observable is $x$. Inverting the row gives two kinds of
input.

* In $D$ choose a marked H position $j$ and an H chain from $\rho$
  to $\mu$ on the other positions.
* In $S$ choose a removable box $y$ of $\rho$ and an H chain from
  $\rho-y$ to $\mu$ on all positions.

At a single active crossing the [Cauchy rule](../hexagon/grid.tex)
pulls the outgoing V content back to the old V content on the
unmarked block, zero on the mark, and coefficients $\beta(y)$
between the two. This follows from
$(x-y)A_{xy}=\alpha(x)\beta(y)$, orthogonality and the zero mean of
the transition measure. A detour preserves the V content. Consequently
the compression to no mark along the whole row is just $y$.
Indeed, unwind the crossings from right to left. Each off-diagonal
term puts a mark at the crossing being unwound and cannot contribute
between two unmarked inputs. In child coordinates this gives $cI-Y$,
since the last child V step adds $c-y$.

For a fixed mark permute it to the first H position. The off-diagonal
coupling to no mark then adds the first H step $\rho-y\to\rho$ with
coefficient $\beta_\rho(y)$. In the reversed child it appends a
common final step at $\eta=\rho^*$, of content $z=c-y$.
Recoloring to make a direct child hit there appends this same step
with coefficient $\alpha_\eta(z)$, by the final child cell. The
complementary hook identity is
$$
 \beta_\rho(y)=h(z)\alpha_{\rho^*}(z),\qquad z=c-y.
 \tag{3}
$$
For any shape $\rho$ in the frame, its transition function satisfies
$f_{\rho^*}(c-t)=-1/[(a-t)(-r-t) f_\rho(t)]$.
This follows by the one-box update starting at the empty shape.
Taking residues gives (3). New child additions outside the frame
have $z=a$ or $-r$ and coefficient zero after applying $h$. Thus
the off-diagonal block is $h(Y)P$ for every partner by H equivariance.

The mark-to-mark block has zero diagonal and exchanges the partner
of the mark with any surviving H name with coefficient one. For two
different marks put them in the first and second H slots. If the
first surviving H step adds $u$ at $\rho$, the matrix entry is
$\alpha_\rho(u)\beta_{\rho+u}(u)=1$ by the hook ratios. All later
steps are spectators since both proposed marks are consumed by then.

The same block is $PYP$. In the child first-content term at the
pivot, its mark moves to any **surviving** child H name by the same
calculation. In the added V star of (2), the swaps retained by $P$
exchange the pivot with another **marked** child V, which exchanges
their H partners with unchanged colors. Together these are all other
H names. This proves (1) by induction, including sectors where
$W$ is rectangular.

## 3. Compression and the discarded sector

Use the child space of every last V extension of the fixed prefix
ending at $\eta$, paired with every legal H chain. This space reduces
$Y$ and $P$. For $P$ this follows by inverting just the last child row
and projecting onto a mark, which leaves that prefix fixed. Include
extensions outside the frame here. Their $h$ is zero and they
decouple from the physical parent. On this space $-r\le Y\le a$.

Write $b=c/2$, $d=(a+r)/2$. The Hermitian matrix
$$
 R=\frac1d
 \begin{pmatrix}
    Y-bI & h(Y)\\ h(Y)& bI-Y
 \end{pmatrix}
 \tag{4}
$$
satisfies $R^2=I$. Its compression to $P\oplus I$ is $(X-bI)/d$.
A query for this **specific** reflection, together with the pivot
recoloring, gives a normalized block encoding of the centered first
content. An arbitrary block encoding of $Y$ need not supply the
positive square root in (4).

There is an extra cancellation on $Q$. Let $c'=\nu_1-\ell(\nu)$
when $\nu$ is nonempty. Fix all other child hits and restrict to
$Q$. By (1) in the child, the first-content term there is $c'I$
minus the **last** grandchild content. Only swaps with other child
survivors remain from the V star in $Y$. They cancel its last-to-first
correction, so in these matching coordinates
$$
       QYQ=c'I-X_{\mathrm{grandchild}}
 \tag{5}
$$
with the pivot placed first. For the empty child $Q$ is zero on
its image. This identity holds before restricting to a particular
V prefix. On the prefix space use its restriction.

In particular, with $Z=QYQ$ on $Q$, the unnormalized block from
the discarded to the kept sector is
$$
 B=\binom{P Y Q}{h(Y)Q},\qquad B^\dagger B=h(Z)^2,\qquad
       XB=B(cI-Z).
 \tag{6}
$$
These follow by multiplying (4). The polar part therefore transports
the interior spectrum. The following argument determines its phases
and the basis within multiplicities.

## 4. The polar map is a whole inverse row

Work in the row coordinates of §2. The child last row has exterior
shapes $\nu,\eta$. In its incoming basis $Q$ consists of an H chain
$$
               (\mu+x)^*\ \longrightarrow\ \eta
$$
and a V step from $(\mu+x)^*$ to $\nu$. Here $x$ is any parent
addable content strictly between $-r$ and $a$. The H chain is exactly
the parent outgoing H chain reversed and complemented. Its content
under $Z$ is $c-x$. Use the child incoming marked basis for $P$ and
the child outgoing basis for $S$ as in §2. Assign zero amplitude to
the extra outgoing states outside the frame.

Let $U$ be the forward parent row. For each such $x$ and each
corresponding parent H chain $w$,
$$
             B\,|w^*\rangle=h(x)\,U^\dagger |w\rangle .
 \tag{7}
$$
Here $P$ is expressed before the child row and $S$ after it.

For the $S$ component, rotate each parent unmarked cell through
$180^\circ$ and complement the vertices. At equal neighbors $\sigma$
the child coefficient divided by the parent one is
$$
 \frac{\alpha_{\sigma^*}(c-y)\beta_{\sigma^*}(c-x')}
      {\alpha_\sigma(x')\beta_\sigma(y)}
   =\frac{h(x')}{h(y)}
$$
by (3), where $y,x'$ are the entering and leaving V contents at
that cell. The Cauchy denominators agree. On a detour $y=x'$ and
the coefficients are one. All vertices fit because both terminal
shapes do. Multiplying along the row telescopes, leaving $h(x)/h(y)$
for the initial V content $y$. The lower block of $B$ supplies
the missing $h(y)$. This works term by term in the intermediate paths.

For a $D$ component move its mark to the first H position.
The parent first crossing has coefficient $\alpha_\rho(u)$.
In the child the mark sits last, and $PYQ$ introduces
$\beta_{\rho^*}(c-u)=h(u)\alpha_\rho(u)$ at that crossing.
The other cells telescope to $h(x)/h(u)$ as before. This proves
(7) with the positive sign for every H partner. In particular
there is no unknown rotation on the space of H chains.

## 5. Covering all contents with two frames

Here is a constant-query version of (7) in the **row coordinates**
just specified. It requires a child reflection in compatible input
and output bases. If $V$ is the forward child row and $T$ its
diagonal outgoing V content, the required oracle is
$$
 \frac1d
 \begin{pmatrix}
 V^\dagger(T-bI)V & V^\dagger h(T)\\
 h(T)V & bI-T
 \end{pmatrix}.
 \tag{8}
$$
This is (4) conjugated on its second copy only. Implementing (8)
by running $V$ and $V^\dagger$ is possible, but does not establish
a speedup. The distinction between (4) in matching coordinates and
(8) matters when aligning different frames.

For this row allow a larger frame than the minimal $a,r$ above.
Put $L=a+r$. For $2x\ge a-r$ use width $a+L$ and height $r$.
Otherwise use width $a$ and height $r+L$. In the chosen frame,
with primed parameters, $|x-b'|\le L/2$ and $d'=L$. Thus every
content is interior and $s_x=h'(x)/d'\ge\sqrt3/2$, including the
two original extremes. Either choice leaves the child with $g$
distinct positive lengths if $\mu$ has $g$, and complementing that
child in its minimal frame leaves $g-1$.

Compute the frame bit from the input $x$, change the H path to the
corresponding $Q$ basis and attenuate by $1/(\sqrt2 s_x)$ on a
success flag. Apply (8), retain $P\oplus I$, and return the success
coordinates to the common parent input layout. Project the frame
bit onto $|+\rangle$. By (7) the resulting block on the entire
row is $U^\dagger/2$. One oblivious amplification step gives the
whole row, since $3C-4CC^\dagger C=U^\dagger$ for
$C=U^\dagger/2$. The number of controlled oracle calls is constant.
All of this is a unitary block construction with no measurement of
the frame choice. For the empty anchor use the closed base case.

This removes a small singular value as an obstacle to the individual
row reduction. Each child oracle still has to act on a coherent
choice of prefixes and all the H indices. Applying it separately
at every singleton pivot or replacing it by the full child growth
row gives no positive exponent saving for unrestricted $S_n$.
A gain would require sharing those conversions over many pivot
slots, including their multiplicity coordinates.

## 6. A whole rectangle component from two interval products

The polar identity also batches. Use $p$ V rows, $n$ H slots and
fixed exterior shapes $\rho$ (southwest), $\mu$ (northeast), with
$n=|\mu|-|\rho|+p$. Choose any frame $a,r$ containing both shapes.
Restrict the parent outgoing paths to peaks inside it. Write
$x_1,\ldots,x_p$ for their V contents. Keep $b,d,h$ as in §§1–3.
Let $U$ denote the full forward rectangle.

Fix **which V slots hit**, with no restriction on their H partners.
For the moment these are the last $k$ V slots. A relabeling gives
other sets, with the usual Young action on the outgoing V chain.
The following recipe gives the projection of $U^\dagger$ onto this
component, multiplied on the input by
$$
                      \prod_{i=1}^p h(x_i).
 \tag{9}
$$

1. Rotate and complement the parent output to a child **input**
   with exteriors $\nu=\mu^*$ and $\eta=\rho^*$. Start with all
   $p$ child V slots unmarked. Let $Y_i$ be the outgoing V contents
   of this child pulled back to its input.
2. Apply $\prod_{i=1}^k (Y_i-bI)$. Retain the component with the
   first $k$ V slots marked and the rest unmarked. Record and remove
   these $k$ edges, deleting both their V and H positions.
3. On the residual child apply its forward rectangle and multiply by
   $\prod_{i=1}^{p-k} h(z_i)$, where the $z_i$ are the resulting
   V contents. Set the weight to zero on peaks outside the frame.
   Reverse and complement back, restoring the removed edges at their
   rotated names. In colored coordinates the last weight is a
   function of the residual child content operators. Returning the
   corresponding output basis must be accounted for separately.

For the proof, apply the factors in step 2 in increasing order.
The child content at $i$ has a first-content term on that slot
and swaps with earlier V positions, by the same cut argument as
(2) for an open grid. The first-content term changes only the
mark status at $i$, as in §2. Each swap preserves the total count
of marked V positions. Thus an increase by $k$ in $k$ factors
forces **every** factor to create a mark. All shifts by $b$ and
all swaps among these positions drop out. The previous marked
positions are flat and can be suppressed together with their H
partners before the next creation. This gives precisely the
direct component of (7), successively at the last $k$ parent rows
in inverse order. Earlier rows are spectators. This use of (7)
works with the current top and bottom shapes at each such row,
since its proof depends only on the two shapes and the common
complement frame.

The remaining unmarked rectangle in step 3 has the same ratio of
cell coefficients as in §4. It telescopes along each V row,
giving the rest of (9). Each path leaving the frame has a first
V addition of content $a$ or $-r$, so extension by zero agrees
with the product. This proves the identity for all H chains and
all marked partner assignments at once.

Both products are functions only of the **two endpoint diagrams**
of an interval, since the contents in a skew difference are
independent of their order. For example, step 2 uses the product
of $t-b$ over the boxes of the first $k$ child V additions. The
weight in (9) is likewise a function of the parent endpoints.
The [colored cut readout](color-spectral.md) gives one way to
get such labels on a valid colored image. The identity avoids
an individual spectral query at each slot for a fixed pattern.
There are still two normalization issues.

* A straightforward normalization of step 2 uses $(d+k)^k$,
  since after several additions an outgoing child shape may
  exceed the frame. Step 3 can use $d^{p-k}$. The ratio of (9)
  to those bounds can be small. The one-row lower bound on
  normalized success cannot simply be applied to the product.
* Even if every component were normalized, choosing the V hit
  set uniformly and retaining the successful components would
  give a factor $\binom pk^{-1/2}$ for the layer of size $k$.
  The components are orthogonal in the output. Their coherent
  assembly without that factor remains a separate task.

These are limitations of the given query construction. They do
not imply a lower bound on the descent circuit.

## Finite checks

The [dense reference](../../../experiments/colored_jm.py) builds
the colored isometry by actual open grids and constructs (1)–(2)
independently by relabeling and matrix functional calculus.
The [tests](../../../tests/test_colored_jm.py) compare every
column for both families, including non-surjective examples.
They also compare (7) entry by entry and check the two-frame
amplification including both extreme contents. The rectangle tests
include every split between direct and surviving rows for two and
three pivots in both minimal and larger frames.

~~~sh
.venv/bin/python -m pytest -q tests/test_colored_jm.py
~~~
