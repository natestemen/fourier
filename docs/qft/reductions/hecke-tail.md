# The terminal Hecke derivative still sees the far end of the word

Could transport at positive deformation be continued using only
short consecutive intervals of positions? There is a long-range
obstruction for the infinitesimal generator. It persists at fixed
positive deformation and in a shrinking window.

Use the [orthogonal Hecke Fourier conventions](hecke-barrier.md#1-basis-trace-and-conventions).
Let $F=F_n(t)$, and use the centered involutions $r_i$ in the
permutation basis and $\widehat b_i$ in the Young basis for the
**right** generator at $i=n-1$. Put
$$
   T_i=F^T\widehat b_i'F,\qquad
   A=F^T F',\qquad
   [A,r_i]=T_i-r_i'.                                         \tag{1}
$$
The equation follows by differentiating $F r_i F^T=\widehat b_i$.
Here $A$ is the generator in **input** coordinates. It differs
from the generator acting on the left of the relative transport.

For $0<t\le1$ take
$$
  h=1+\lceil1/t\rceil,\quad a=\lceil1/t\rceil,\quad
  w=\left\lceil100\log(2/t)/t\right\rceil,\quad
  r=w+a,\quad n\ge (h+1)w+a+1 .
$$
The logarithm in $w$ is natural. On the physical permutation
register, $T_i$ has operator distance at least $10^{-5}$ from
every operator supported on the last $n-hw$ positions. Thus
even excluding just the first $O(t^{-2}\log(2/t))$ positions
can cost a constant error. A candidate for $A$ formed by a sum
of terms on consecutive intervals of lengths at most $n-hw-1$
has operator error at least $10^{-5}/2$. Indeed only terms
meeting the last pair contribute to the commutator, which
would be supported in the indicated suffix. Also $r_i'$ is
supported on the last pair and $\|r_i\|=1$.

Support here means literal action on the designated positions,
possibly compressed back to permutations, with no dependence on
the other positions. Section 5 gives a separate consequence for
operators on arbitrary subsets **with a per-subset norm bound**.
These statements give no gate lower bound for a finite-step
relative unitary or an absolute QFT.

## 1. Two inputs with exactly the same suffix

Set $y=n-hw-r\ge1$, $z=e^{-2t}$ and $[d]=\sinh(td)$ in this
note. Use the decomposition into three consecutive intervals
of lengths $hw,y,r$. Apply the following commuting right Hecke
projections to the identity permutation and normalize.

* On the first interval use any one Young tableau projector
  of shape $\lambda$, either $\lambda_0=(hw)$ or
  $\lambda_1=(w^h)$.
* On the middle interval use the one-column projector.
* On the final interval use the one-row projector.

Call the states $\psi_0,\psi_1$. These are products across the
intervals with identical middle and final factors. Indeed each
projection is a linear combination of words of adjacent Hecke
generators within its interval, which only compare and exchange
the values there. The first factors are supported on permutations
of $[hw]$, the other factors on permutations of their own
disjoint value sets. Therefore the norms of the images of the
two states under any suffix operator agree, even after
compression to permutations.

For any element $X$ of the right algebra the expectation in the
normalized projected identity is $\tau(PXP)/\tau(P)$, with
$P$ the product of the projectors and $\tau$ the
coefficient-of-identity trace. This applies to $T_i^\dagger T_i$
because it is blockwise a matrix on the right Young index alone.
The trace is $\sum_\nu\beta_\nu\operatorname{Tr}_\nu$, with
$$
  \beta_\nu=z^{\sum_j\binom{\nu_j}2}
     \prod_{\square\in\nu}\frac{1-z}{1-z^{h_\square}} .        \tag{2}
$$
This is the [generic degree formula](hecke-barrier.md#1-basis-trace-and-conventions)
with the powers of $e^{2t}$ extracted from the hooks. The trace
factors across the three interval algebras, as seen on the
identity vector. In particular
$\tau(P)=\beta_\lambda\beta_{(1^y)}\beta_{(r)}$.
Using dimension weights of the ordinary regular trace here
would give different probabilities.

In each input, focus on the intermediate shape
$\kappa=(\lambda,1^y)$. Its probability is
$$
 \frac{\beta_\kappa}{\beta_\lambda\beta_{(1^y)}}
    =\prod_{j=1}^{\ell(\lambda)}
      \frac{1-z^{\lambda_j+\ell(\lambda)-j}}
           {1-z^{\lambda_j+\ell(\lambda)-j+y}}
    \ \ge\ 1-hz^w .                                          \tag{3}
$$
Indeed this choice has a unique extension of the fixed prefix
tableau by $y$ boxes, all in the first column. Every generator
of that interval acts by the one-column eigenvalue. The rank
there is one and the last interval cancels in the trace ratio.
Only the old first-column hooks change in (2).

## 2. Conditional law on the last strip

Given this intermediate tableau, the last projector selects
horizontal strips $\nu/\kappa$ of size $r$. To check necessity,
two skew boxes in the same column would include a consecutive
vertical cover. There is a linear extension listing that cover
consecutively, obtained by putting all other predecessors of
the upper-in-order endpoint first. The coefficient at this
tableau in a one-row vector must vanish since a generator
acts there by the other eigenvalue. Legal adjacent swaps
connect all extensions and propagate the zero by their nonzero
off-diagonal entries.

In the two cases at hand a horizontal strip consists of
independent row runs, whose words can be shuffled in any order.
Their content intervals are separated by at least one missing
integer. Let $x_j$ be the largest content of run $j$ and
$y_j=x_j-d_j$ for its remaining length $d_j>0$. With $l=\sum d_j$
the law of the last box in the normalized one-row vector is
$$
        p_j=\frac{[d_j]}{[l]}
                   \prod_{k\ne j}\frac{[x_j-y_k]}{[x_j-x_k]} . \tag{4}
$$
Use this rule recursively to delete the selected endpoint.
For a proof all factors are positive. The sum of the numerators
in (4) equals $[l]$ by expanding
$\prod_k [u-y_k]/[u-x_k]$ in partial fractions of $X=e^{2tu}$.
Its values at infinity and zero differ by $2[l]$, and the
residue at $X=e^{2tx_j}$ divided by that pole is twice the
corresponding numerator. For two distinct last endpoints at
distance $d>0$, the probabilities for the two orders given
by successive deletions have ratio
$$
  \frac{\Pr(\text{larger then smaller})}
       {\Pr(\text{smaller then larger})}
          =\frac{[d-1]}{[d+1]}
          =\frac{1-\tanh(t)\coth(dt)}{1+\tanh(t)\coth(dt)} .
$$
This follows by canceling the unchanged factors, including
when a run disappears. Positive square roots therefore satisfy
the centered $+1$ eigenvector equations on every legal swap,
and equal-row consecutive boxes already have eigenvalue $+1$.
Connectivity gives uniqueness. Thus the conditional probability
of a particular $\nu$ is exactly
$$
                       \frac{\beta_\nu}{\beta_\kappa\beta_{(r)}} . \tag{5}
$$
In this calculation the intermediate shape projection commutes
with the last interval, and the chosen prefix to $\kappa$
has rank one. This also explains why the conditional right
tableau statistics within $\nu$ are given by (4).

For a rectangle $\lambda=(W^H)$, where $(W,H)=(hw,1)$ or
$(w,h)$, write the three possible run lengths as $A,B,C$.
They occur in row one, row $H+1$ and a new last row. Here
$A+B+C=r$, $B\le W-1$, $C\in\{0,1\}$. The new columns are
$W+1,\ldots,W+A$, then $2,\ldots,B+1$, and possibly column
one. These are all horizontal strips. Omit empty runs.
Define $(z;z)_k=\prod_{i=1}^k(1-z^i)$. The probability (5)
is bounded above by
$$
 z^\Delta\,\frac{(z;z)_r}{(z;z)_A(z;z)_B(z;z)_C},\qquad
 \Delta=\sum_{\text{new boxes}}(\text{column}-1)-\binom r2 .    \tag{6}
$$
Old hooks can only increase and the new hooks within each run
are the integers from one to its length.

## 3. The two suffixes give different axial distances

**First input.** For $W=hw$ we have
$\Delta\ge A(W-r+1)$ since each added top box displaces a
column of index at most $r$ or increases the sum still further.
The ratio in (6) is at most $(1-z)^{-A-1}$. Summing over
$C=0,1$ bounds the chance of $A>0$ by
$$
         \frac{2}{1-z}\sum_{A\ge1}
                     \left(\frac{z^{hw-r+1}}{1-z}\right)^A.
$$
For $A=0$ the last two letters are in the same row except
possibly when $C=1$. In that case (4) gives the probability of
the singleton last at most $z^B$, since
$[u]/[u+B]\le e^{-tB}$ for $u>0$ and two such ratios occur.
Conditionally on the other run ending the word, the same bound
with $B-1$ applies immediately before it. Including (3), the
total chance of different final rows is at most
$$
 h z^w+\frac{2}{1-z}\sum_{A\ge1}
         \left(\frac{z^{hw-r+1}}{1-z}\right)^A+2z^{r-2}
       <2^{-180}.                                             \tag{7}
$$
Here $z^w\le(t/2)^{200}$, $1-z\ge t/2$, $h\le3/t$ and
$z^{hw-r+1}\le e^2 z^w$.

**Second input.** Now $W=w$. Write $A=a+j$ where
$j=w-B-C\ge0$. We have $\Delta\ge j(a+j)$ by taking the
smallest possible $w-j$ other columns. For each $j$ there
are at most two choices. Since
$$
   -\log(z;z)_\infty=\sum_{l\ge1}\frac{1}{l(e^{2tl}-1)}
                   \le\frac1{2t}\sum_{l\ge1}\frac1{l^2}<1/t ,
$$
equation (6) bounds the chance of $j>3/t$ by
$2\sum_{j>3/t}\exp(3/t-2tj^2)\le 2e^{-15/t}/(1-e^{-6})$.
Together with (3) this gives probability at least $1/2$ of
the indicated intermediate shape with
$A\ge1/t$, $A-1\le4/t$ and $B\ge1/t$.

On these shapes consider the event of ending with a letter
from $B$ followed by one from $A$. Set $g=w-1-B+h\ge h$,
so the endpoint distance is $d=A+g$. Without the singleton,
(4) gives the following two probabilities in deletion order.
$$
   \frac{[A]}{[A+B]}\frac{[g+A+B]}{[g+A]}\ge1-z^A ,
   \qquad
   \frac{[B]}{[A-1+B]}\frac{[g]}{[g+A-1]}
                      \ge e^{-8}(1-z^B)(1-z^g).
$$
These inequalities follow by factoring $[x]=e^{tx}(1-z^x)/2$.
With a singleton present each probability acquires a factor
at least $1/4$. Indeed the extra product ratio in (4) exceeds
one and the change of the total-length denominator contributes
$[l]/[l+1]\ge e^{-1}(1-e^{-2})>1/4$ for $l\ge1/t$.
Thus the displayed event, including the probability of its
shapes, has mass at least
$$
                     e^{-8}(1-e^{-2})^3/32 > 5\cdot10^{-6}.   \tag{8}
$$

## 4. From the tableau calculation to support

In each two-dimensional Young block with axial magnitude
$d\ge2$ the derivative of the centered generator has square
$\gamma_d^2 I$ with
$$
    \gamma_d=\frac{a_d'}{\sqrt{1-a_d^2}},\qquad
    a_d=\tanh t\coth(dt),\qquad
    a_d'=\operatorname{sech}^2 t\,\coth(dt)
                     \left(1-\frac{d\sinh(2t)}{\sinh(2dt)}\right).
$$
At $d=1$ the derivative vanishes. For all $d\ge2$ it is
bounded, for example by $10$. Indeed $a_d\le a_2<0.8$.
For $dt\ge1$ use $\coth(dt)\le\coth(1)$. For $dt\le1$
the last parenthesis is at most
$1-2dt/\sinh(2dt)\le 2(dt)^2$ by the power series.
On (8) we have $dt\ge2$ and
$d\sinh(2t)/\sinh(2dt)\le2\sinh(2)/\sinh(4)<1/3$.
In particular $\gamma_d>1/10$ there.

The squared norms of $T_i\psi_j$ are the expectations of
$\gamma_d^2$ in the trace calculations above. Equations (7)
and (8) bound the first norm by $10\cdot2^{-90}$ and the
second from below by $10^{-4}$. Since any suffix operator
has equal image norms on these two inputs, the triangle
inequality gives the claimed separation.

## 5. A budget bound even for nonconsecutive subsets

Let $A_*=\sum_e H_e$ be any approximation to the input generator
$A$ with operator error at most $10^{-6}$. Assume the
[mean-field normalization](shared-partition.md) on arbitrary
subsets of size $1\le k\le R$,
$$
                \|H_e\|\le\gamma/\binom{n-1}{k-1}.
$$
No pattern symmetry is needed. The terms can be compressed to
the permutation space. A term missing the final pair commutes
with $r_i$ since $r_i$ preserves permutations and acts on
the pair alone. A term missing the first $hw$ positions gives
a suffix operator after commutation. The remaining terms meet
both sets, so their total norm is at most
$$
       2hw\gamma\sum_{k=2}^R
          \frac{\binom{n-2}{k-2}}{\binom{n-1}{k-1}}
                =\frac{hw\gamma R(R-1)}{n-1}.
$$
Omitting them changes the commutator by at most twice this
amount. Since $r_i'$ is a suffix operator, (1) and the
separation above require
$$
               \boxed{\displaystyle
                   \gamma R^2=\Omega\!\left(
                       \frac{nt^2}{\log(2/t)}\right).}          \tag{9}
$$
For instance a pointwise fit to this generator on $[t/2,t]$
with the same error and arity has integrated budget times $R^2$
at least $\Omega(nt^3/\log(2/t))$, provided the size condition
holds throughout the interval. A direct application of the
simulation to the same input-side generator at fixed positive
deformation would therefore require a different normalization
or growing arity beyond polylogarithmic. The
[output-side pattern bound](hecke-arity.md) addresses a different
generator and permits arbitrarily large pattern coefficients.

The [checks](../../../tests/test_hecke_tail.py) use the actual
Fourier derivative blocks on small permutations, compare (4)
with independent adjacent-generator projectors, and test
the trace ratios and the probability bounds.
