# A collective transfer for the mixed signs

There is a way to remove a factor of the alphabet size from the
**number of rounds** for the mixed part of a signed word reset.
One round couples all opposite-sign pairs to an initially empty
fermionic register. It reduces the expected number of excess negative
letters by a constant fraction on every input, including inputs with
arbitrarily long first rows and columns. The angle is independent of
the shape. A large fixed suffix ensures the hypotheses of this statement.

The result concerns one explicit Hamiltonian. Its implementation in
quasilinear **gates** remains open. The unrestricted reduction in §5
also needs ordinary (one-sign) resets and one public embedding. It
does not assume access to matrices on Young or multiplicity indices
in order to describe the Hamiltonian.

## 1. Padding and the integer to be reduced

Use $p$ positive and $p$ negative names. Multiply a word by the
inversion parity of its negative subword. This changes the
[signed word convention](color-quasilinear.md) to the graded swap,
with a minus on every exchange of two negative letters. The basis
change is a reversible merge count. Set $L=16p$ and
$$
       \tau=((p+L)^p,p^L).
$$
Append **two separate** suffixes. In each of $p+L$ columns take an
alternating permutation of all $p$ positive names. Then in each of
$p+L$ rows take a positive uniform permutation of all $p$ negative
names in the original convention, converting to graded signs at the
end. The [two seed arguments](uniform-words.md#2-preparing-a-copy-for-every-child-shape)
give position types $((p+L)^p)$ and $(p^{p+L})$. By restriction to
each suffix separately the total shape $\lambda$ contains both,
hence contains their union $\tau$. The suffix itself can have
several joint types. This costs $\widetilde O(p^2)$ gates.

Write $A$ for the top $p$ rows of $\lambda$ and $B$ for the remaining
rows. Let $\alpha,\beta$ denote position types on the positive and
negative subwords. The even letter groups act with highest weights
$\alpha,\beta^\top$ by ordinary Schur–Weyl duality. Thus
$\ell(\alpha),\beta_1\le p$ and $c^\lambda_{\alpha\beta}>0$.
Adding the $p$ vertical strips of $\beta$ to $\alpha$ adds at most
$p$ cells per row. Likewise adding $\alpha$ adds at most $p$ per
column. It follows that
$$
 B_1\le p,\qquad \alpha_p\ge L,\qquad
 (\beta^\top)_p\ge L,\qquad B\subseteq\beta,\quad \alpha\subseteq A .
$$
In particular
$$
         r=N_- -|B|=|A|-|\alpha|,\qquad 0\le r\le p^2             \tag{1}
$$
where $N_-$ counts negative letters. At zero the only pair is $A,B$
and the LR coefficient is one since $\lambda/A=B$ up to translation.

Use the odd raising operators $R_{ia}$, summing the replacement of
negative $a$ by positive $i$ over all slots with the sign of the
number of preceding negative letters. They commute with the graded
position action. The two positions of a graded swap give the same
signed sum on either side, and the other terms see unchanged
parity. Write $E^+,E^-$ for ordinary collective matrix units within
the two alphabets. With $u=(i,a)$ and $v=(j,b)$,
$$
 \{R_u,R_v\}=0,\qquad
 \{R_u,R_v^\dagger\}=D_{uv}
        =\delta_{ab}E^+_{ij}+\delta_{ij}E^-_{ba}.                 \tag{2}
$$
Distinct slots cancel in the anticommutators and equal slots give
the displayed matrix units. Regard $D$ as an operator on an auxiliary
pair index tensored with the word. All these operators respect the
total position type.

For injectivity we need an unnormalized identity. Let $\kappa$
be the sum of column minus row over a diagram. On the joint types
$$
 \sum_u R_u^\dagger R_u
   =pN_-+\kappa_\lambda-\kappa_\alpha-\kappa_\beta .
$$
The diagonal terms give $pN_-$. The other terms are exactly the
mixed transpositions, with the parity of the intervening negative
letters. Subtract the same-sign transposition sums on the two
subwords from the full sum. For two negative positions the graded
transposition gives a minus independent of the intervening letters.
Now $\kappa_\lambda=\kappa_A+\kappa_B-p|B|$.
Every cell in $A/\alpha$ has content at least $L+1-p$ and every
cell in $\beta/B$ has content at most $p-L-1$. Thus the right side
is at least $(2L+2-p)r$. In particular the column $R=(R_u)_u$
is injective at each positive degree and kills degree zero.

## 2. A normalization estimate uniform in both arms

A very long row can make the preceding raw estimate far from sharp.
On degree $r$ we obtain the uniform operator comparison
$$
              \tfrac34 r I\ \le\ K=R^\dagger D^{-1}R
                    \le\ \tfrac54 r I .                         \tag{3}
$$
All bounds here and below are on entire isotypic spaces with
$\lambda\supseteq\tau$. The inverse acts jointly on the auxiliary
index and the word. It is used only in the proof.

First $D\ge (2L-p)I$. Factor the determinant power $L$ from each
even irrep. What remains in each case is polynomial and can be
embedded in ordinary tensor powers. The positive part of $D$ after
subtraction is a sum of unnormalized Bell projectors. The negative
part is a sum of swaps with the auxiliary negative index, a
Jucys–Murphy element with least content at least $1-p$.

For two auxiliary pairs let $T_{jk}$ swap their positive coordinates
minus the swap of their negative coordinates. The relations (2)
and the ordinary action on $R$ give
$$
 [D_{uv},R_w]=\sum_x (T_{12})_{uw,vx}R_x .
$$
For $s$ other pairs antisymmetric under **simultaneous** pair
exchanges, one has
$$
              \left\|\sum_{k=1}^s T_{0k}\right\|\le 2p .         \tag{4}
$$
In fact the positive permutation types of the $s$ indices have
at most $p$ rows. Their transposes occur on the negative indices
since the simultaneous action is sign. Hence they also have at
most $p$ columns. Adding the auxiliary positive index gives
contents between $-p$ and $p$ in the Jucys–Murphy sum. The
negative argument is identical. The sums preserve the antisymmetry.

On degree $r$ form the injective map
$$
       (C_r v)_{u_1\ldots u_r}=R_{u_r}\cdots R_{u_1}v .
$$
Its output is alternating with word degree zero. A matrix $D_j$
on an extra pair $j$ moved through the column of raisings on slots
$S$ becomes $D_j-\sum_{k\in S} T_{jk}$ on the lowered word.
This follows one slot at a time from the commutator. It also holds
for the inverse on this image because the shifted operator on the
alternating slots is at least $2L-3p$.

Anticommute $R^\dagger$ in $C_r R^\dagger D^{-1}R$ through the
$r$ factors. The last term vanishes because $r$ raisings kill
degree $r-1$. A contraction at slot $j$ moves the resulting
$D_j$ through the later slots only. The inverse passes through
all slots other than $j$. Moving the original rightmost $R$ back
into slot $j$ cancels the contraction sign $(-1)^{j-1}$. Thus
$$
 C_r K =
 \sum_{j=1}^r
 \left(D_j-\sum_{k>j}T_{jk}\right)
 \left(D_j-\sum_{k\ne j}T_{jk}\right)^{-1} C_r .                  \tag{5}
$$
After subtracting the identity in each summand the left factor
becomes $\sum_{k<j}T_{jk}$. The inverse preserves antisymmetry
among all other slots, hence (4) applies to this subset too.
The norm of each difference on the image is at most
$2p/(2L-3p)<1/4$. Apply (5) to any eigenvector of the Hermitian
$K$ and divide by the nonzero norm of its image. This proves (3)
without using a condition number for the many-body change of basis.

## 3. A short transfer with a fresh register

Introduce $p^2$ fermion modes $f_{ia}$ initially empty, taking all
odd operators on words and modes to anticommute. For instance use
word parity before the usual occupation-string sign in $f$. Set
$$
 H=\sum_u(f_u^\dagger R_u+R_u^\dagger f_u),\quad
 b=\sum_u f_u^\dagger f_u,\quad t_*=\frac8{\sqrt L}.             \tag{6}
$$
Run $e^{-itH}$ for uniform $0\le t\le t_*$. For every initial
degree $r$ and every normalized input, the mean final $b$ is at
least $r/8$. Both the word's position type and $r_{\rm word}+b$
are conserved. In particular the transfer runs in the desired
direction in expectation without learning $r$.

Here is the estimate. The even generators commuting with $H$ are
$$
 G^+_{ij}=E^+_{ij}-\sum_c f_{jc}^\dagger f_{ic},\qquad
 G^-_{ab}=E^-_{ab}+\sum_k f_{ka}^\dagger f_{kb}.
$$
They transform $R$ and $f$ in the same way, so their commutators
with the contracted products vanish. Let $G$ be (2) with those
generators. On each bath degree $D-G$ is the sum of positive
auxiliary swaps minus negative auxiliary swaps with all the
particles, by the formula for a one-body operator on an exterior
power. Thus (4) gives
$$
    \|D-G\|\le 2p,\qquad G\ge L I,\qquad
    \tfrac12 r_{\rm word} \le R^\dagger G^{-1}R\le 2 r_{\rm word}.
                                                                    \tag{7}
$$
The last follows by comparing $G$ with $(1\pm 2p/(2L-p))D$
in quadratic form and using (3). This avoids any bound on the
ratio of the longest row to the shortest.

Use Heisenberg evolution $O(t)=e^{itH}O e^{-itH}$, and stack the
vectors $y_u(t)=f_u(t)\psi$ for the initial state $\psi$. Direct
commutation gives $i\dot f=R$ and $i\dot R=D f$. Consequently
$$
 y''=-D(t)y,\qquad \|y\|^2=\langle b(t)\rangle=:h(t),\qquad
 \tfrac12(r-h)\le y'^\dagger G^{-1}y'\le 2(r-h).
$$
In particular the metric $G^{-1}$ is **constant**, even while
the individual entries of $D(t)$ move. Differentiate
$F=\mathrm{Re}\,y^\dagger G^{-1}y'$ to obtain
$$
 F'\ge\tfrac12(r-h)-(1+2p/L)h\ge r/2-2h,\qquad
 |F|\le\sqrt{2/L}\,r .
$$
The second inequality uses Cauchy–Schwarz in that metric. Since
$y(0)=0$, integration gives
$$
        \frac1{t_*}\int_0^{t_*}h(t)\,dt
           \ge \left(\frac14-\frac{\sqrt2}{16}\right)r\ge r/8 .    \tag{8}
$$
All estimates are quadratic forms. Different initial degrees have
orthogonal conserved total degrees even after the step, so the
expectation bound holds on arbitrary superpositions.

## 4. Finite precision and the remaining one-sign operations

For word length $M$ use a power-of-two grid of left endpoints on
$[0,t_*]$ with at least $128t_* M p^4$ points. Indeed
$\|H\|\le 2 M p^2$, $\|b\|\le p^2$ imply $|h'|\le 4 M p^4$.
The loss is at most $1/32$, and at $r=0$ there is no loss. It
suffices to keep the weaker expected contraction $15/16$ of (1).
Prepare the grid index in a uniform superposition, retain it and
the used modes, and repeat with fresh registers. For
$k=\lceil16\log(p^2/\eta^2)\rceil$ rounds the probability outside
degree zero is at most $\eta^2$. This follows by conditional
expectation on the fresh bath, with all old registers treated as
references. The grid index needs only $O(\log(M+p))$ bits.

Let $V$ be the resulting ideal finite-grid isometry and $\Pi$ the
projection onto degree zero, separately in each shape. The polar
isometry of $\Pi V$ is within $2\eta$ of $V$ by its singular values
in $[\sqrt{1-\eta^2},1]$ and the leakage estimate. It is an exact
position intertwiner. The projection and polar operation are only
comparisons in the error proof. Neither requires a gate. Approximate
evolutions to error $\eta/k$ each on the promised fresh inputs add
at most $\eta$.

On the comparison image, stably pack positive and negative letters,
retaining their placement. Use one
[ordinary highest-weight reset](word-super.md#1-pure-reset-interfaces)
on each subword, treating the negatives in the graded convention as
ordinary words twisted by the sign of position permutations.
Interleave the output words and erase the placement. These operations
are intertwiners, since crossing different signs just changes the
placement and swaps within a sign use the corresponding subword action.
They preserve the full position type. The two highest copies on the
subwords now have position types $A,B$. Each occurs once in the
chosen realization, and the joint induction contains $\lambda$ exactly
once. Record $A,B$ as $\lambda$, which they determine. Thus the word
has a common physical copy $E_\lambda$ with all previous data in its
spectators. No shape has been guessed.

## 5. The unrestricted implication

Here is one way to use the padding without multiplying the word
length at every level of a tree. At a merge of size $m$ use the
[equal-frequency reduction](uniform-words.md) with
$p=3\lceil\sqrt m\rceil$ and active length $n=6\lceil\sqrt m\rceil^2$.
We need its one-sided extractor. Append the two suffixes of §1,
so $M=n+2p(p+L)$. Use §§3–4 on this length. To calibrate the
resulting copy it suffices to have one public embedding
$J_\Gamma:[\Gamma]\to W_p(|\Gamma|)$ into physical signed words.
Choose a shape consisting of
$$
   \Gamma_i=p+L+\lfloor M/i\rfloor\quad (i\le p),\qquad
   (\Gamma_{>p})^\top_j=L+\lfloor M/j\rfloor\quad (j\le p)
$$
with the lower part of width $p$. It has $O(M\log(2p))$ boxes.
Every possible total $\lambda$ fits since $\lambda_{p+1}\le p$
and $i\lambda_i,j\lambda'_j\le M$.

Append a row-order suffix to a supplied standard tableau of
$\lambda$, apply $J_\Gamma$ and run the **same** reset on its
first $M$ places, with no extra padding. They have type $\lambda$
containing $\tau$ by restriction. This gives $E_\lambda|P\rangle$
times a state independent of $P$ even with the remaining slots
entangled. As in [the calibration proof](color-quasilinear.md#3-calibrating-the-root-with-one-fixed-shape),
prepare this for a known tableau, swap the physical words and undo
the calibration. Read the first $n$ entries of the recovered total
tableau, leaving all other fields as spectators. This is the required
one-sided extractor. All comparison adjoints are applied on images.

Write $C(M)$ for a circuit for (6) on a fresh bath with its time
controlled by the grid index, $B(M)$ for a pure reset on up to $M$
positions and $p$ names, and $J(|\Gamma|)$ for the embedding.
A single extractor uses, up to quasilinear bookkeeping,
$$
                 3k C(M)+6 B(M)+2J(|\Gamma|).
$$
The balanced tree needs at most nine extractors or adjoints per
merge in each of four passes. Each depth has total original size
equal to the input size. With $\eta$ and all other errors a
sufficiently small inverse-polynomial share of the requested error,
quasilinear bounds on these three costs would imply the full clean
two-index quasilinear QFT. Only square-scale pure resets are needed.

This is a sufficient gate target. Equation (6) contains $Mp^2$
slot and mode combinations. Enumerating them even once would
already break the budget. Nor is a scan of all positions for
each layer of disjoint pairs within the budget. For comparison,
on a matching of positive to negative names the odd ladders can
each remove at most one negative occurrence, by (2). Such a layer
can remove at most $p$ in all, whereas a single collective round
works at every degree up to $p^2$. The circuit cost of moving
that much information by (6) is the main unresolved issue in
this step.

## 6. Numerical checks

The [finite matrices](../../../experiments/word_bath.py) use two
names of each sign and $L=32$. On degree zero take the two even
highest weights $(34+u,34)$ and $(32+v,32)$. Build higher degrees
by ordered products of odd lowering operators. Their Gram matrices
follow from commuting the adjoint of the first factor across each
product by (2). The matrices are positive definite in these examples.
Change to orthonormal coordinates before computing spectra.

For each total degree $r=1,2,3,4$ diagonalize (6) in all sectors
of that conserved degree. Average the bath occupation by integrating
the phases of every eigenvalue difference over $[0,t_*]$, then
compress to initially empty modes. Here are the extrema over **all**
unit inputs and all four degrees, dividing both observables by $r$.

| $(u,v)$ | Normalized $K/r$ | Mean final $b/r$ |
|---|---:|---:|
| $(0,0)$ | 0.98529 to 1.01563 | 0.51615 to 0.51996 |
| $(2,1)$ | 0.98539 to 1.01551 | 0.51699 to 0.52134 |
| $(24,0)$ | 0.98718 to 1.01563 | 0.48109 to 0.51816 |

The [tests](../../../tests/test_word_bath.py) include the scalar
frequency at degree one and both distinct eigenvalues at degree two
for the first example. The spectral simulations do not implement
the time evolution in a gate-efficient way.
