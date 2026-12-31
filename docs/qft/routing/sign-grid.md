# Simultaneous row and column masks for the hidden exchange

A [signed replacement](merge-joint-transport.md) keeps the two
marked group actions. Repeating it on the occupied permutation
suggests removing one row or column at a time. On square shapes
there is an obstruction to this strategy even when its intermediate
multiplicity rotations are arbitrary. The stabilizer of a single
output record forces low purity for any short sequence of removals.
Sections 4–5 quantify this for a model of encoders. This concerns
the [purity test](frame-resource.md#4-an-encoder-with-no-tableau-readout),
without a gate lower bound for arbitrary circuits.

There is a way to bypass that stabilizer. Take **all** the rows on
one side and **all** the columns on the other, with opposite signs.
The resulting signed incidence transform separates the two carriers
exactly. One vector-valued score for each shape suffices for the
entire operation. Its definition requires only sums of physical
trial amplitudes and classical sorting signs. A rapid circuit
achieving these scores remains open.

## 1. The transform and its signs

Write $G=S_n$, $N=n!$, $d_\lambda=\dim[\lambda]$. A permutation $g$
takes positions $x$ to values $g(x)$. The two words are

* $A$ on the **values**, with $\lambda_i$ copies of row name $i$,
* $B$ on the **positions**, with $\lambda'_j$ copies of column name $j$.

Let $I_\lambda(A,B;g)$ vanish unless
$$
        x\mapsto \big(A(g(x)),B(x)\big)
                  \text{ is a bijection from }[n]\text{ to }\lambda .
$$
On a bijection use the following sign. For each column $j$ read
$A(g(x))$ at the positions $x$ with $B(x)=j$, in increasing $x$.
Take the product of the signs of sorting these lists increasingly.
Define
$$
   \boxed{\displaystyle E|g\rangle=\sum_{\lambda,A,B}
        \frac{d_\lambda}{N} I_\lambda(A,B;g) |\lambda,A,B\rangle .} \tag{1}
$$
In particular each column of the $\lambda$ block has $N$ nonzero
entries, one for each labeling of the cells. Its squared norm
is $d_\lambda^2/N$. At a fixed pair of masks there are
$\prod_i\lambda_i!\prod_j\lambda'_j!$ compatible permutations.

The two words transform separately under $g\mapsto u g v^{-1}$.
On $A$ just permute positions by $u$. On $B$ permute positions
by $v$ and include the product of sorting signs for the lists
$v(x)$ on each old column, with $x$ increasing. For an adjacent
swap this is a minus sign exactly on equal letters. Write $D$
for the two actions together.

Use $R,C$ for row and column reading, $H,K$ for the groups within
their rows and columns respectively, and $w$ for the permutation
from column numbers to row numbers of the same cells. Let $u_A$
and $u_B$ be the stable permutations from the successive row and
column blocks to the corresponding fibers of the two words. Define
$$
 \begin{aligned}
 J_+(A,i)&=\sqrt{d_\lambda |H|/N}\,
                      \rho_\lambda(u_A)_{i,R},\\
 J_-(B,j)&=\sqrt{d_\lambda |K|/N}\,
                      \rho_\lambda(u_B)_{j,C}.
 \end{aligned}
$$
Both are real isometries by group orthogonality, summing over
cosets since $R$ is $H$-invariant and $C$ is $K$-alternating.
For $b^\lambda_{ij}=F_n^\dagger|\lambda,i,j\rangle$ the claim is
$$
             E b^\lambda_{ij}
              =|\lambda\rangle J_+|i\rangle\otimes J_-|j\rangle . \tag{2}
$$
Indeed the coefficient of $(\bigoplus J_+\otimes J_-)F_n$ at
$A,B,g$ equals
$$
      \frac{d_\lambda\sqrt{|H||K|}}{N}
                 b^\lambda_{R,C}(u_A^{-1}g u_B).
$$
The [signed orbit identity](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
gives the support $u_A^{-1}g u_B=h w k$ with $h\in H,k\in K$.
There is precisely one such pair on a bijective filling. In
column $j$, $k$ sends successive positions to their ranks by
target row, and $h$ changes the within-row assignments. This
gives exactly (1) with its stated sign. Thus $E$ is an isometry
on all inputs. It requires no choice of a basis on repeated
Littlewood–Richardson spaces.

## 2. One trial score per shape

Suppose $V$ is a reversible trial from permutations to the two
words of §1, a shape and arbitrary work $Z$. Use the block with
valid outputs and initialized inputs. Write $V_{\lambda,A,B;g}$
for its work vector. Define
$$
             a_\lambda=\frac{1}{d_\lambda N}\sum_{g,A,B}
                    I_\lambda(A,B;g)\, V_{\lambda,A,B;g}.         \tag{3}
$$
If $\min_\lambda\|a_\lambda\|\ge\alpha>0$ for a known lower
bound, the clean cost of (1) is
$\widetilde O((\operatorname{cost}(V)+n)/\alpha)$ including
inverse precision. The trial can mix shapes and need preserve
neither action. In particular the scores may have different
phases and point in unrelated directions in the work space.

**Proof.** Average over independent $u,v\in G$, applying
$g\mapsto u g v^{-1}$ before the trial and $D(u,v)^\dagger$
on the word outputs. Initialize two uniform keys and take their
blank block after unpreparation, retaining $Z$. Validity tests
and key actions use reversible sorted lists in quasilinear cost.
The representation of the input is
$\bigoplus_\gamma[\gamma]\boxtimes[\gamma]$. For a target
label $\lambda$ the positive word module contains only shapes
dominating $\lambda$, and the negative one only shapes dominated
by $\lambda$, by successive horizontal and vertical Pieri.
Equality has one copy on each side, since at equality every
successive strip has to fill its entire row or column. The only
common input is therefore $\gamma=\lambda$, with one joint copy
given by (2). Orthogonal projection onto the intertwiners gives
the averaged block $\bigoplus_\lambda E_\lambda\otimes a_\lambda$
where $E_\lambda$ is the $\lambda$ output block of (1). Its
coefficient is the Hilbert–Schmidt inner product with $E_\lambda$
divided by $d_\lambda^2$, precisely (3). This proves in particular
$\|a_\lambda\|\le1$.

Apply the [constant-success polar construction with threshold $\alpha$](frame-anchor.md#2-turning-the-comparison-into-an-embedding)
to this block, obtaining (2) times the unit vector
$z_\lambda=a_\lambda/\|a_\lambda\|$ in work. The following
cleanup also removes unknown phases.

1. Retain the two desired words and their label. Supply a second
   copy of the label with $J_+|C\rangle,J_-|R\rangle$.
   These two states are easy. Prepare $b^\lambda_{C,R}$ and
   $b^\lambda_{R,C}$ separately by the signed orbit and inversion.
   Compress the first permutation by its right $H$ invariance,
   leaving the row mask, and the second by its right $K$ sign,
   leaving the column mask. In the stable coset decomposition
   the within-block orders are uniform with precisely those
   characters, so both unprepare by sorted scans.
2. Use these two new words and the actual $z_\lambda$ as the
   input to the inverse amplified operation. Equation (2)
   returns $b^\lambda_{C,R}$ with blank work. Reverse its
   preparation controlled by the retained label.

All calls to the adjoint use their ideal images in the error
comparison. A constant number of amplified calls suffices.
The purification works for coherent superpositions of shapes.
Taking the trial equal to $E$ gives score one everywhere.

## 3. What this would solve

A clean $E$ gives a direct shape readout. On two inputs of the
same shape apply it twice, swap the row words and reverse.
This implements the [hidden left exchange](merge-exchange.md)
with no shape phase. Conversely given that exchange and a clean
shape readout, prepare $b^\lambda_{C,R}$ and swap its left
index with that of $b^\lambda_{i,j}$. This gives
$b^\lambda_{C,j}$ and $b^\lambda_{i,R}$. Invert the former and
compress both by their respective right characters as in §2,
giving (2). The [character transform](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
allows shape readout using exchange.

For the unrestricted QFT one still needs the standard Young
coordinates. For example the [one public matching](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
suffices together with (3). In this case the character transform
can be omitted, since (1) displays the shape itself. The trial
test concerns simultaneous removal of all hidden permutation
indices into ordinary words. It gives no fast solution for the
public matching by itself.

## 4. A constraint on residual permutations

Consider an isometric encoder $U$ on the physical group register,
equivariant for both $S_n$ actions. Its records can consist of

* disjoint named packets of endpoints on either side, each
  unordered with a trivial or alternating character,
* any number of residual bijections between corresponding
  remaining sets on the two sides, and passive registers.

The action relabels the endpoints and permutes the records up to
the prescribed signs. The packet sizes, signs and number of
residual bijections can vary coherently. We allow arbitrary
intertwiners into this space, including arbitrary complex linear
combinations of multiplicity paths. The description imposes no
requirement of recording those paths.

For a shape $\lambda$, let $D$ be a lower bound, uniform over
all records with nonzero amplitude on that shape, on
$\prod_a d_{\mu_a}$. Here $\mu_a$ are any types on the residual
bijections compatible with the packet characters on both sides.
The empty product is one. Apply a further arbitrary isometry
$T$ from records to a pair of banks $C_1,C_2$, with at most $K_0$
nonzero entries in each **row** in the record basis. This includes
any globally reversible classical encoding with arbitrary phases
at $K_0=1$. Follow by arbitrary separate unitaries on the two
banks. For the resulting encoder the
[bank purity](frame-resource.md#4-an-encoder-with-no-tableau-readout)
is at most
$$
                          \min(1,K_0/D).                       \tag{4}
$$

To prove this put
$M_x(i,j)=\langle x|U b^\lambda_{ij}\rangle/d_\lambda$
for each record $x$. The squared Frobenius norms sum to one.
Fixing $x$ leaves the packet subgroups, acting with their
specified signs, and a diagonal group for each remaining
bijection, using that bijection to identify the two endpoint
orders. Thus $M_x$ lies in the character spaces of its packet
groups, and is an intertwiner for all the residual groups.
Decompose those groups on the two sides. In these coordinates
it is a direct sum of arbitrary matrices on copies tensored
with identities of dimensions $\prod_a d_{\mu_a}$. Conjugating
to the two original orders leaves the singular values unchanged.
Every nonzero singular value has multiplicity at least $D$, so
$\|M_x\|^2\le\|M_x\|_F^2/D$.

After the recoding let $M'_{ab}=\sum_x T_{ab,x} M_x$.
The squared operator norm of the block matrix with rows $(a,i)$
and columns $(b,j)$ is at most $\sum_{a,b}\|M'_{ab}\|^2$,
by applying Cauchy–Schwarz to the norms of the vector blocks.
The latter sum is bounded by
$$
          K_0\sum_{ab,x}|T_{ab,x}|^2\|M_x\|^2\le K_0/D.
$$
This controls the largest squared Schmidt coefficient of the
normalized state for the purity test. The purity is no larger.
Separate final unitaries preserve it. The same proof with
$\|M_x\|_F^2/D_x$ retains record-dependent lower bounds $D_x$.

## 5. A square requires many simultaneous packets or a dense step

Take $\lambda=(s^s)$, $n=s^2$. Suppose first there is one
residual permutation and at most $t$ signed packets on one
specified side. The other side is unrestricted within §4.
By Pieri the residual shape $\mu$ is obtained by deleting $h$
horizontal strips and $v$ vertical strips in some order,
$h+v\le t$. It contains the rectangle
$$
                        ((s-v)^{s-h}).
$$
Indeed deleting a horizontal strip shortens each column by
at most one and the vertical statement is transposed.
For $t\le s-2$ the rectangle contains a two-row or two-column
rectangle of longer side at least $m=\lceil(s+2)/2\rceil$.
By branching this gives
$$
         D\ge d_{(m,m)}=\frac{1}{m+1}\binom{2m}{m}.            \tag{5}
$$
Thus even polynomially sparse row mixing leaves exponentially
small purity in $s$. To strip the square down to a one-dimensional
remainder using only such packets needs at least $s-1$ removals.
This last count is sharp for residual dimension, by deleting
$s-1$ whole rows.

For many residual permutations let their number be at most $b$
and their total size be $r$. Each packet uses at most $s$ letters
by Pieri, so $r\ge n-ts$. Each residual shape is contained in
the square by restriction. At sizes $r_a$ the hook formula gives
$$
       \prod_a d_{\mu_a}\ \ge\ \prod_a\frac{r_a!}{(2s)^{r_a}}
                \ \ge\ \left(\frac{r}{2 e s b}\right)^r      \tag{6}
$$
for $r>0$, by convexity. For example $t\le s/2$ and
$b=\operatorname{polylog}(n)$ force $D=\exp(\Omega(n\log n))$.
The hit count and the internal LR matrices do not enter this bound.

In particular a serial scheme that strips off one signed packet,
retains its masks and repeats on the same residual permutation
must pay $\Omega(n^{3/2})$ **scanned letters** for nonnegligible
purity if each step scans the remaining letters and final mixing
is polynomially row sparse. The first $\lfloor s/2\rfloor$
such steps still each have at least $n/2$ letters. This statement
also applies with variable stopping time in worst-case volume,
since stopping all branches earlier satisfies (5).
It only bounds this scan model. It does not preclude simultaneous
packet creation, densely mixing the residual data, or a circuit
that avoids the two-bank test.

At the other extreme (1) uses one packet for every row on the
left and one for every column on the right. On the square this
uses $s$ packets per side, leaves no residual permutation, and
has purity one by (2). Its gate count remains the issue.

The [finite checks](../../../tests/test_sign_grid.py) compare the
incidence sign and coefficient with independent Young matrices,
test the averaged trial and its cleanup, and inspect the forced
singular-value multiplicities for a balanced signed replacement.
