# Constant error on individual words suffices for the rectangle steps

The [endpoint reduction](hecke-carrier.md) uses a relative transform
$W_N^*=F_N(0)^T C_N$ twice per hidden action. Here $C_N$ is the
[signed RSK bijection](hecke-crystal.md). There are two relaxations.

* All size-$2n$ calls can use **constant accuracy**. In fact,
  only a basis-input test for a particular block motion is needed
  at that size. The algorithm tolerates arbitrary column phases
  there and can still recover RSK to any clean operator precision.
* At size $n$ it suffices to solve a **one-sided** intertwining
  problem on permutation words. The second tableau, including
  its basis and all its phases, need never be specified. This
  last step still needs accuracy proportional to the requested
  QFT error.

These are sufficient conditions for the full approximate Young QFT.
A quasilinear circuit meeting them remains open.

## 1. A test on the padded words only

Use the public rectangle rounds in the [carrier proof](hecke-carrier.md#5-iterating-on-the-remaining-subword).
For a round of width $b$, height $H=\lfloor n/b\rfloor$ and area
$a=bH$, let $x$ be the word of length $2n$ obtained by concatenating

1. the fixed rectangle word of length $a$,
2. an arbitrary word of length $m\le n$ with insertion height
   at most $H$, shifted by $a$,
3. the increasing high letters through length $2n$.

Let $h$ exchange the blocks of lengths $a,n$, fixing any final
padding. The ideal unitary is
$A_h=(W_{2n}^*)^\dagger L_h W_{2n}^*$ with $L_h$ ordinary left
multiplication. Let $M$ be **any reversible quantum circuit**
with its physical adjoint. Require, just on these basis words,
$$
      \min_{|\omega_x|=1}
       \|M|x,0\rangle-\omega_x (A_h|x\rangle)|0\rangle\|
                        \le 1/8 .                               \tag{1}
$$
There is no condition on the other columns. One can also use the
fixed equal-half motion at the next power of two from the carrier
proof. No phases need to be supplied to the algorithm.

Let $J$ be the reversible classical display change with a blank
register for the emitted columns. The [independence of the
multiplicity vector](hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
gives
$$
             J(A_h|x\rangle)|0\rangle
                   =(A_h|x'\rangle)|c_x\rangle,                \tag{2}
$$
where $c_x$ is the saved column list and $x'$ is the padded
word after replacement. Both $x$ and $x'$ are in the test set.
Additional work is blank in this equation. Choose a reversible
extension of $J$ and of all its sorting and validity tests away
from the ideal inputs.

The physical trial $D=M^\dagger J M$ therefore satisfies
$$
  \|D|x,0,0\rangle
       -\omega_x\overline{\omega_{x'}}|x',c_x,0\rangle\|\le1/4 .
$$
Indeed replacing the first call costs $1/8$. Comparing the
result of (2) with the physical forward call at $x'$ costs
another $1/8$, by unitarity of the physical adjoint. This
never applies a basis-column bound to a superposition of
unrelated columns. The inverse trial has the same guarantee
on the exact basis pair $(x',c_x)$ by unitarity. In either
direction the probability of a wrong classical result is at
most $1/16$, also when ignoring work.

## 2. Removing all errors and phases from the classical map

Let $f$ denote the ideal injective basis map of one round,
including all retained labels. Keep the source untouched and
make $l$ fresh basis copies by XOR. On each copy run the
forward trial with separate blank work. For a fixed source
these trials are independent, including in the presence of a
repeatable coherent error. Use the same physical circuit each
time with its work reset by allocating fresh registers. A
majority of the complete output strings is wrong or absent
with probability at most
$$
                       2^l (1/16)^{l/2}=2^{-l}.
$$
Compute the majority reversibly with a fixed fallback. XOR
the result into an external register and reverse the entire
preparation including the copies. The clean error compared
with XOR by $f$ is at most $2\cdot 2^{-l/2}$ even for an
arbitrary initial target register. Indeed the two XORs agree
on the good component, and each has norm one on the bad
component. Source labels are retained throughout, so the
difference is a direct sum in that register. This is an
operator bound, including on entangled inputs. Any column
phases disappear in the reversal.

Do the same for the inverse trial on the ideal image. A forward
XOR into blank space followed by the inverse XOR erases the
source. Telescoping compares the inverse only on the ideal
image. Ordinary gather, scatter, list updates and final column
decoding are unchanged. With $r=1+\lfloor\log_2 n\rfloor$,
$l=\lceil2\log_2(4r/\xi)\rceil$ suffices for RSK error $\xi$
in either direction. There are at most $8rl$ uses of $M$ or
its adjoint in total and $\widetilde O(n)$ other gates.
Sorting copies and computing the majority remain quasilinear
as $l$ is logarithmic. This gives $C_n$ and $C_n^\dagger$
by handling the known sign.

For instance, an implementation of $W_{2n}^*$ with clean
error $1/16$ suffices for (1), by conjugating $L_h$. By
[the endpoint estimate](hecke-crystal.md), error $1/32$ at
finite parameter $-T$ with
$T\ge\log(256\binom{2n+1}2)$ suffices. Neither this value of
$T$ nor the required accuracy of that circuit depends on
the final precision $\xi$.

## 3. The last call may use any second-index basis

On each size $N$ define $A_g=(W_N^*)^\dagger L_g W_N^*$.
Suppose a circuit $V_N$ on words, with clean work, is within
$\delta$ of some unitary satisfying
$$
                       L_g V_N^0= V_N^0 A_g
                    \qquad(g\in S_N).                           \tag{3}
$$
Then $V_N^0 (W_N^*)^\dagger$ commutes with all $L_g$.
In the real Young basis this commutant is precisely the
direct sum of identity on the first tableau tensored with
an arbitrary unitary on the second, by Schur's lemma. No
basis for those second factors is needed.

At $N=2n$ use $\delta=1/16$ and $M=V_N^\dagger L_h V_N$,
which meets (1) by (3). At $N=n$ the circuit $C_n V_n^\dagger$
is within $\xi+\delta$ of a one-sided Young transform on the
left regular action. The [four-use decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
then gives the full transform with error at most $4(\xi+\delta)$
plus the errors of its signed orbit preparations. In particular
$\xi=\delta=\epsilon/16$ leaves half the budget for those operations.
The log-precision calls to $V_n$ number at most four.
When the standard gauge at $n$ is available, simply use
$C_n(W_n^*)^\dagger$ with one accurate size-$n$ call.

An alternative mathematical certificate for (3) allows a mean
over the group. For a unitary $V$ on the legal space put
$B_g=L_g V-V A_g$ and suppose
$$
             \left\|\mathbb E_g B_g^\dagger B_g\right\|
                               \le \eta^2,\quad\eta<1 .
$$
The exact intertwiner $Z=\mathbb E_g L_g^\dagger V A_g$
satisfies $\|Z-V\|\le\eta$ by Cauchy–Schwarz on every input.
Thus all singular values lie in $[1-\eta,1]$. The unitary
polar factor of $Z$ is still an intertwiner, since $Z^\dagger Z$
commutes with every $A_g$. It is within $2\eta$ of $V$ by
the singular value bound. This certificate is used only for
analysis. There is no twirl or polar circuit to implement.
The mean retains a worst case over input vectors.

## 4. Why freeing the second index still requires a different circuit

For $N\ge2$ even the single relation (3) at $g=(1\,2)$ forces
substantial motion, regardless of the second-index basis. In
RSK word coordinates $A_{(1\,2)}$ is diagonal with entries
$\pm1$. The first two entries of a standard tableau are in
the same row or column, so the Young generator has no
off-diagonal term. Thus **every** basis word sent through
$V_N^0$ gives a left swap eigenvector. Its distribution is
invariant under exchanging values 1 and 2. These values cannot
occupy the same position, so the probability of finding value
1 at its original position is at most $1/2$.

The [motion estimate](hecke-motion.md#1-upper-bound-for-arbitrary-paths)
also holds for the location of a fixed **value**. Indeed in a
column indexed by word $x$ use position $i=x^{-1}(1)$ in the
same support count. Every changed location requires a second
changed position. Deleting all such entries amounts to pinching
by the orthogonal projectors for the location of 1, so it
preserves anti-Hermiticity and the same Duhamel comparison
applies. Hence a normalized subset evolution on permutations
within operator error $\delta$ of any solution of (3) needs
$$
      \int\gamma(z)L(z)^{3/2}\,dz
                 \ge (1/\sqrt2-\delta)\sqrt{N-1}.
$$
This permits arbitrary interaction strengths within the blocks
that keep value 1 in place. A direct circuit can instead exchange
1 and 2 coherently by sorting. The estimate explains why the
normalization used in the short-time simulation cannot suffice
on its own, even with the second index free.

The [checks](../../../tests/test_hecke_accuracy.py) use unknown
phases, a coherent rotation with large operator error but small
individual column errors, and a freely mixed second index.
The amplification in §2 applies to the word rewriting, with
no inference that a generic constant-error quantum transform
can be amplified in this way.
