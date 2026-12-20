# The rectangular carry fixes the full Clifford frame

For the **specific** [highest-weight carry](higher-carry.md), the
physical swap costs two calls to the rectangular converter (one
forward and one inverse) and $\widetilde O(m)$ other gates, **uniformly
in the height**. Here $p$ is even, $q\ge p$, $m=pq$, $c=q-p$ and
$\beta_i=q+p+1-2i$. The result covers the whole physical space,
including spin insertion. With the [uniform carry cost](carry-cost.md)
this is quasilinear up to $p=O(\sqrt{\log\log(m+4)})$. At larger
heights the converter itself still has an expensive local gate.
The result removes the extra cost of learning an
[arbitrary copy gauge](swap-gauge.md) for this choice of converter.

The key formula is a triangular Cholesky factor. It comes from
factoring an ordered product of raising operators across **each cut
in the color alphabet**. The product is initially only known to be
invertible on the rectangular input. The argument also proves it is
a scalar multiple of a unitary.

## 1. An unnormalized change of basis

Use the notation of the [colored tensor construction](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates).
Let $\mathcal D$ be the ordinary determinant-weight highest space
$[(q^p)]\otimes D$ and $\mathcal V$ the highest space at $\beta$
in the same tensor. Identify the latter with $V_\beta$ by its
shifted frames. Write $C_a$ for the spin axis at diagonal box $a$,
$\Pi_T$ for full shifted spin parity, and $\alpha$ for the last
shifted axis. On a path ending in row $i$ write $x=\beta_i-1$,
$a_x=x(x+1)/2$. Then
$$
 Q_{aa}|_{\mathcal V}=\sqrt{\beta_a}C_a,\qquad
 L_m|_{\mathcal V}=\sqrt{a_x}\,\alpha.
$$
On $\mathcal D$ use $\gamma_j$ for the original spin axes.
Set $r=\binom p2$ and
$$
 H:\mathcal D\longrightarrow\mathcal V,\qquad
 H=\prod_{a<b}^{\text{application order lexicographic}} Q_{ab}.
$$
Thus $Q_{12}$ acts first. This raises weight $(q^p)$ to $\beta$.
All its images are highest. Indeed each input path has top
$\beta$ by [the rectangular dimension argument](higher-carry.md#4-carry-columns-and-the-terminal-unitary),
the raising factors preserve the JM squares, and no nonempty lowering
word ends at the top weight. The adjoint restricted to this target
is precisely the full carry column followed by removal of its
right-hand $\gamma_1^r$ convention (equivalently the column is
$H^\dagger C_1^r$). Thus $H$ is a bijection. It intertwines each
difference-lift generator with $(-1)^r T_j$ and takes spin parity to
$(-1)^r\Pi_T$ by similarity. The highest frames are even by their
construction from parity-preserving projections and plane rotations.

Write
$$
 W_j=(-1)^r H\gamma_j H^{-1},\qquad W=W_m.
$$
These are algebraic Clifford axes, with Hermiticity still to prove.
They have signed covariance $T_j W_l T_j=-W_{s_j(l)}$.
$W$ commutes with earlier JM squares because $\gamma_m$ anticommutes
with the earlier JM operators. Those squares determine the whole
path since the endpoint is fixed. On each path $W$ is odd,
anticommutes with every earlier nondiagonal axis and satisfies
$$
                   \{W,L_m\}=\sqrt2 c I .                     \tag{1}
$$
Indeed on the source $\{\gamma_m,L_m\}=\sqrt2 J_m$ with $J_m$
the last ordinary JM operator, equal to $cI$ on the rectangle.
The two factors of $(-1)^r$ cancel.

## 2. The cut argument

We claim $\{W,C_a\}=0$ on a path ending at $i$ whenever $a<i$.
Split the colors as $A=[1,i-1]$, $B=[i,p]$ and write
$H=H_B K$ where $K$ applies the roots whose first index is in
$A$, then $H_B$ applies those internal to $B$. Let $P$ test that
the last site has color in $B$.

* $P$ commutes with $H_B$. On the image of $K$ the $B$ colors
  carry the ordinary determinant power $q-|A|$. To see this,
  for each $a\in A$ the factors $Q_{ab}$ with $b\in B$ are
  consecutive and anticommute in pairs. They transform as a
  dual vector under $GL(B)$, so their full ordered product
  transforms by the inverse determinant. All internal $A$
  factors commute with $GL(B)$, and $P$ also commutes with it.
* $H_B$ is injective on this determinant space, including after
  applying $P$. Split by the locations occupied by $B$. On each
  summand this is exactly the rectangular bijection of §1 for
  height $|B|$ and width $q-|A|\ge |B|$, tensored with the other
  colors. The proof also works when the number of these sites is
  odd. Keep the full ambient even spin and order these axes first,
  treating all unused axes as future axes in the
  [highest frame argument](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge).
  The rectangular character and equal tableau counts hold for
  both parities by [Bessenrodt, Theorem 3.2 and degree comparison](https://www.iazd.uni-hannover.de/fileadmin/iazd/Bessenrodt/Publikationen/mixkron.pdf#page=5).
  In particular the difference axes on an odd set span its
  even-dimensional zero-sum space, giving copies of the basic spin.
  The height-one product is the identity.
* $P K\gamma_m=(-1)^{r-r_B}\gamma_m P K$ where
  $r_B=\binom{|B|}2$. Every factor in $K$ acting at the last site
  would send it into $A$, and no later factor in $K$ can send it
  back. After $P$ only old-site terms survive.

On the given highest path define $J=P K H^{-1}$. It is injective
because $H_B J=P$ there and evaluation on the leading last color
$i\in B$ is injective by the highest frame construction. For $a<i$,
$$
 J Q_{aa}=(-1)^{r_B} Q_{aa} J,\qquad
 J W=(-1)^{r_B}\gamma_m J.
$$
For the first equality apply $H_B$ to both sides. The images agree
since $Q_{aa}$ commutes with $P$ and anticommutes with each factor
of $H_B$. Both preimages are in the $B$ determinant space as
$Q_{aa}$ commutes with $GL(B)$. The second equality uses the
old-site property. Finally $\{Q_{aa},\gamma_m\}=2e_{aa}(m)$
vanishes on the range of $J$. Injectivity proves the claim.
This argument uses no adjoint in place of an inverse.

## 3. From triangular support to real axes

By (1) and §2 the odd Clifford expansion on the path is
$$
 W=d_x\alpha+A_i,\qquad
 d_x=\frac{c}{\sqrt{x(x+1)}}\ (x>0),\qquad d_0=0 ,
 \qquad A_i\in\operatorname{Cl}^{\rm odd}(C_i,\ldots,C_p).
                                                               \tag{2}
$$
At $x=0$ the last axis itself is $C_p$. In an odd expansion,
anticommuting with an axis excludes every blade containing it.
The coefficients in $A_i$ are independent of the path to the last
corner. Indeed $W$ anticommutes with $T_j$ for $j<m-1$.
On a legal exchange its off-diagonal difference axis transports
each diagonal axis with a minus sign, giving equality of the
coefficients. Such exchanges connect all prefixes with the same
shape, as adjacent exchanges connect linear extensions.

Identify the $C_a$ formally across path blocks and order the corners
**bottom to top** by $x=c,c+2,\ldots,c+2p-2$. Then
$$
 \tfrac12\{A_i,A_j\}=G_{xy}I,\qquad
 G_{xx}=1-d_x^2,\quad
 G_{xy}=\frac{a_x+a_y-c^2}{a_x+a_y-(a_x-a_y)^2}\quad(x\ne y).
                                                               \tag{3}
$$
The diagonal follows from $W^2=I$. For different corners use an
order ending in $y,x$, with penultimate axis $z$. Put
$g=(\sqrt{a_x}\alpha-\sqrt{a_y}z)/(a_x-a_y)$,
$u=g^2=(a_x+a_y)/(a_x-a_y)^2$. The diagonal block of
$W_{m-1}=-T_{m-1}WT_{m-1}$ on this order is
$$
 u A_i+(1-u) A_j-d_x g\alpha g+(1-u)d_y z .
$$
The switch transports the diagonal axes with a minus sign.
The stay axis uses only nondiagonal letters even if one content
is zero. Taking half the anticommutator with (2) gives
$u(1-d_x^2)+(1-u)\{A_i,A_j\}/2-d_x^2/(a_x-a_y)=0$,
which is (3). This computation also applies at $x=0$.

The matrix $G$ is positive definite by the
[square](square-frame.md#1-a-positive-diagonal-scaling) and
[rectangular](rectangle-spin.md#6-sparse-implementation-and-checks)
frame bounds. Write $L=\operatorname{chol}(G)$ with positive
diagonal. Then exactly
$$
 \boxed{\displaystyle
     A_i=\sum_{b=1}^{p+1-i} L_{p+1-i,b}\, C_{p+1-b}.}          \tag{4}
$$
In fact the first residual uses only $C_p$. Inductively subtract
the projection onto earlier rows using (3). What remains
anticommutes with $C_{i+1},\ldots,C_p$, so by (2) it is a multiple
of $C_i$. Its square is the positive Schur complement. This gives
a real triangular factor up to column signs.

To fix the signs, $Q=\sum_a Q_{aa}=\sum_j\gamma_j$ satisfies
$H Q=(-1)^r Q H$ on $\mathcal D$. In commuting it through the
product each extra term replaces $Q_{ab}$ by $2E_{ab}$. Sort even
positives to the right, where they kill the determinant, and odd
positives into fixed order without repetition, using the
[colored tensor relations](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates).
Commutators shorten the words. A surviving odd subset would have to
carry the total weight of all positive roots with fewer factors,
impossible by the strictly positive heights $b-a$. Hence
$$
 \tfrac12\left\{A_i,\sum_a\sqrt{\beta_a}C_a\right\}=I
$$
by conjugating $\{\gamma_m,Q\}=2I$. In the positive Cholesky
factor every strict subdiagonal entry is nonpositive by elimination
from (3). The first column sign is therefore positive, and once the
previous signs are positive the new diagonal must be positive too.
This proves (4).

Consequently $W_m$ is Hermitian. Signed covariance gives this for
all $W_j$. Hence $H^\dagger H$ commutes with all $\gamma_j$.
It also commutes with all input generators, so it commutes with
the ordinary Young action and the full spin algebra separately.
By irreducibility it is a positive scalar. Replacing $H$ by its
unitary polar part $U$ preserves (2)–(4).

## 4. A decoder without any calibration

Use the public Cholesky frame in increasing $x$ order on a
spectator spin with axes $w_b$ and parity $\Pi_W$. Put
$$
 Z=C_1^r,\qquad B_R=Z U e^{\mathrm i\pi\Pi_\gamma/4},\qquad
 F_b=Z(\mathrm i\Pi_T C_{p+1-b})Z,\qquad
 E_0=\mathrm i^{p/2}C_1\cdots C_p .
$$
The difference-lift carry is $ZU$. Here the source is the basic
spin $A_m$, so the input parity rotation replaces the conjugate-spin
conversion in the carry statement. In fact
$e^{\mathrm i\pi\Pi_\gamma/4}S_j e^{-\mathrm i\pi\Pi_\gamma/4}
=(\gamma_{j+1}-\gamma_j)/\sqrt2$. The $F_b$ commute
with $T$, satisfy the Clifford relations and have volume $E_0$.
Indeed reversing the diagonal order gives $(-1)^r$ and conjugation
by $Z$ gives the same sign. For $M=\mathrm i\Pi_T\alpha$,
$$
 B_R\gamma_m B_R^\dagger
    =\sum_x P_x\left(F(L_{x,:})+d_x M\right),                 \tag{5}
$$
where $P_x$ tests last content and the row of $L$ is indexed by
content. This uses $U\Pi_\gamma U^\dagger=(-1)^r\Pi_T$.
The two signs cancel in the parity-rotated axis. $Z$ leaves $M$
unchanged wherever $d_x\ne0$.

Let $S$ exchange the two Clifford systems $F_b,w_b$ by the
[ordered monomial swap](swap-gauge.md#2-a-small-swap-handles-the-gauge).
Put $E_*=I$ for a square and $E_*=E_0$ otherwise, and take
$$
 G=S\left(\tfrac{I+E_*}{2}\otimes I+
              \tfrac{I-E_*}{2}\otimes\Pi_W\right).
$$
It commutes with $T$ and takes $E_* w_b$ to $F_b$. In the nonsquare
case $M E_0$ commutes with all $F_b$ and $E_0$, so
$G(M E_0\Pi_W)G^\dagger=M$. Thus $G$ sends $E_*D_m$ to (5),
where $D_m$ is the [raw physical axis](rectangle-spin.md#1-a-local-correction-at-the-last-box).
By covariance it does the same for every label.

For completeness, the nonsquare orientation really is $E_0$ here.
The even volume of the $E_*D_j$ equals $\Pi_D$ since $E_0$
commutes with all raw axes for $c>0$. The aligned volume in (5)
is $B_R\Pi_\gamma B_R^\dagger=\Pi_T$. Since $\Pi_T E_0$ commutes
with both Clifford systems and the control,
$G^\dagger\Pi_T G=\Pi_T E_0\Pi_W$. Hence
$\Pi_D\Pi_T\Pi_W=E_0$ as required. For a square the raw axes
themselves are used.

The decoder $(B_R^\dagger\otimes I)G$ therefore exposes every
corrected physical axis as an explicit basic axis. Use it around
the [explicit fixed swap with parity phase](swap-gauge.md#1-which-axes-must-be-matched)
or a selected ordered product, then undo it. Diagonal labels are
found by a scan. Products of $F_b$ reduce to parity and selected
diagonal Majoranas with signs from the order, implemented by
sorting and prefix parities. The Walsh swap takes two selectors.
Changing an already specified proper orthogonal public frame to
Cholesky coordinates costs $O(p^2)$ plane rotations. With a reversed
orientation one must transport spectator parity as well. The formulas
here fix the Cholesky convention throughout.

There are two calls to the specified basis change in total and
$\widetilde O(m)$ additional bounded-arity gates and workspace since
$p^2\le m$. Divide the error budget among the two calls and the
remaining gates by a unitary hybrid. The Cholesky entries need
not be computed in this decoder. They enter only to identify
the frame. The [reference checks](../../../tests/test_triangular_gauge.py)
test the raising product, terminal formula and local Clifford algebra.

## 5. The exact normalization of every partial product

There is a useful consequence for trying to implement the change of
basis directly. In one-based lexicographic application order, **every
prefix** of
$$
               \prod_{a<b}\frac{Q_{ab}}{\sqrt{q+b-2a}}         \tag{6}
$$
is an isometry on $\mathcal D$. In particular the whole product is
$U$ with its absolute phase. The order of application is part of
this claim.

First, §§1–3 on scalarity work for any rectangular subalphabet of
height $h$ and width $w\ge h$, even if $hw$ or $h$ is odd. Use a
full even ambient spin and include all unused axes as future ones.
They anticommute with $W$ and the raising product commutes with
them up to its degree sign. This excludes them in (2) and gives
commutation of the squared norm with the whole ambient spin at the
end of §3. The last step works as well with a single row. The
even-height requirement in §4 concerns the spectator.

Within a determinant of width $w$, consider only the first row
of operations $Q_{12},\ldots,Q_{1,\ell+1}$. Restrict to these
$\ell+1$ colors by splitting over their locations. This is still
a determinant of width $w$ on that alphabet. The whole raising
product there has scalar squared norm on the determinant. After
the first row, colors $2,\ldots,\ell+1$ are a determinant of
width $w-1$ by the cut argument, so the remaining product has
scalar squared norm there too. Dividing proves scalarity for
the first row alone.

Evaluate this scalar on a product of $w$ normalized alternating
columns of size $\ell+1$, averaging the ambient spin by normalized
trace. An assignment of each of the $\ell$ source colors to one
column specifies which occurrence is changed to color one. No
site repeats. Two terms have zero spin trace unless the acted-on
site sets coincide, by orthogonality of the Clifford blades. For
any starting word and assignment with $n_j$ changes in column $j$,
a contributing second word must agree outside the changed sites,
and inside them it can permute the changed colors arbitrarily
within each column. Its assignment is then forced. The alternating
sign of each such permutation cancels the reordering sign of the
spin product. Hence the squared norm relative to the input is
$$
 \sum_{n_1+\cdots+n_w=\ell}
    \binom{\ell}{n_1,\ldots,n_w}\prod_j n_j!
    =\ell!\binom{w+\ell-1}{\ell}
    =w(w+1)\cdots(w+\ell-1).
$$
At row $a$ the remaining colors have width $w=q-a+1$. Taking the
ratio for $\ell=b-a$ and $\ell-1$ proves (6).

### What is still missing in the circuit

The [joint row circuit](row-inverse.md) resolves the successive
amplification problem below by including the even raises and
all earlier colors of the row. It gives $\widetilde O(mp^3)$
gates for (6) in the explicit color tensor.

At the input to factor $(a,b)$ the two counts are $s=q+b-2a$
and $t=q-a+1$. The normalized block
$Q_{ab}/\sqrt{s+t}$ is a contraction, since $Q_{ab}^2=0$ and
$\{Q_{ab},Q_{ba}\}=E_{aa}+E_{bb}$. It is accessible in the explicit
color tensor by a two-color operation. On sites of these colors
the sum $Q_{ab}+Q_{ba}$ is a signed sum of Majoranas after a
two-letter Hadamard basis change. Divide it by $\sqrt{s+t}$ to get
a unitary there. Sort the active sites to the front, transporting
their spin axes with the same order, implement the signed uniform
axis and undo the sorting. Equivalently apply the controlled
orthogonal rotations directly along the sorting network and
reverse them. The site mask is unchanged throughout. Retain only
the branch increasing count $a$, which selects the requested
block. A public scan costs $\widetilde O(m)$ gates.

The success probability on the promised image is exactly
$s/(s+t)\ge1/2$. This is a statement about a **compression**.
It does not imply that the ambient success projector preserves the
input subspace. Amplification at an intermediate step would need
a usable reflection about that image or another way to reset the
failure component. Multiplying the blocks directly gives clean
amplitude $\prod_{a<b}\sqrt{s/(s+t)}=\exp(-\Theta(p^2))$
since $t\le s<2t$. The two endpoint conversions between explicit
colors and tableau registers also require circuits. Thus the
short product alone gives no quasilinear gate bound.
The [optimal two-color filter](pair-filter.md) shows that even
unlimited use of the pair's $E,Q$ algebra cannot achieve a clean
step at all pairs.

The [direct tensor reference](../../../experiments/triangular_gauge.py)
checks (6) and the final axis against polynomial JM projectors,
including the odd nine-site square in an ambient spin. The
[tests](../../../tests/test_triangular_gauge.py) also compare the
terminal formula against the independently computed local Gram
gate through three rows, check the parity of the public copy
axes, and verify the Cholesky sign condition through height 64.
Two [exact four-row samples](../../../tests/test_sampled_gauge.py)
expand the raising product backward at selected words, separate
the last two corners by the JM square, and check the resulting
identities coefficientwise on all spin inputs to that determinant
seed. These samples cover only the specified output coefficients.
