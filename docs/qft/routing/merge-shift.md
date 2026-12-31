# A physical change of spectator size by one

Take the [signed replacement](merge-flow.md) on $k$ marks. After
the parity twist and orbit compression let $U_p$ denote its full
matrix for spectator size $p$. This note derives a **unitary
factorization on physical matching registers** from the
[determinant Gram](merge-determinant.md#1-statement).

For integral $p>k$ the relative gate $U_p^\dagger U_{p-1}$ has a
proposed circuit of size
$$
             \widetilde O\left(k\,\frac{p}{p-k}\right).          \tag{1}
$$
It uses one-edge changes, swaps and functions of the number
of already matched edges. It needs no marked Fourier transform.
All hole counts and arbitrary coherent carriers are allowed.

Composing with the [small-ratio algorithm](merge-local-flow.md)
gives a proposed $\widetilde O(k^2)$ physical bound for the
whole signed gate at **$p=k$**, including both parity changes.
The individual shifts are quasilinear away from balance. There
are still order $k$ shifts between $2k$ and $k$. Section 5
explains the obstruction to taking one large shift with the
same method.

The [batched implementation](merge-batch-shift.md) replaces
the inverse circuit in §4. It lowers (1) to
$\widetilde O(k\sqrt{p/(p-k)})$ and yields a proposed
subquadratic bound with the collective construction.

## 1. Change of measure

Use the rank conventions of [degree orthogonalization](merge-flow.md#2-orthogonalize-by-degree).
Let $N$ count physical holes and let $A$ add one legal edge
with coefficient one. Write $Z_p=U_p T_p$ with the triangular
matrix in order of increasing edge count. Put
$$
  D=\sqrt{1-N/p},\qquad Q=U_p^\dagger D U_{p-1}.
$$
Then $\operatorname{polar}(Q)=U_p^\dagger U_{p-1}$ exactly,
with all singular values between $\sqrt{(p-k)/p}$ and one.

The square root is the change of weight since
$Z_{p-1}=D Z_p D^{-1}$. In addition,
$$
 N Z_p=Z_p\left(N-A(p-N+1)^{-1/2}\right).
$$
Indeed each extra edge of an extension contributes once
to the second term. Substitution gives
$$
 \begin{aligned}
 Q^\dagger&=T_{p-1}D T_p^{-1},\\
 Q&=T_p\left(1-N/p+\frac{A}{p}(p-N+1)^{-1/2}\right)
                       D^{-1} T_{p-1}^{-1}.                    \tag{2}
 \end{aligned}
$$
The first expression forbids a decrease of edge count by $Q$.
The second permits an increase of at most one. **There are
only two block diagonals**, even though the two polar factors
are individually dense.

## 2. Both diagonals from one Gram

On a matching of size $n=k-h$, let $\lambda\vdash n$ denote
the internal permutation type. The two marked types
$\alpha,\beta\vdash k$ each extend it by a horizontal strip.
These labels are used only in the proof. Put $z=p+h$ and use
$c(x)$ for the content of a box. Write
$$
 C_z(\lambda)=\prod_i\frac{z+i}{z+i-\lambda_i},\qquad
 F_p(\lambda)^2=
 \frac{(p)_h(z)_h C_z(\lambda)}
      {\prod_{\gamma\in(\alpha,\beta)}
             \prod_{y\in\gamma/\lambda}(z-c(y))}.
$$
The products $(p)_h$ are falling. The rank diagonal of $T_p$
is $F_p^{-1}$ by [the Gram formula](merge-determinant.md#1-statement).
Consequently the diagonal $Q_0$ is positive and
$$
 Q_0^2=(1-h/p)\frac{F_p(\lambda)^2}{F_{p-1}(\lambda)^2}
 =\frac zp\frac{C_z(\lambda)}{C_{z-1}(\lambda)}
 \prod_{\gamma\in(\alpha,\beta)}
             \prod_{y\in\gamma/\lambda}
                        \left(1-\frac1{z-c(y)}\right).          \tag{3}
$$

On a channel $\lambda\to\mu=\lambda+x$ of $A$, the degree-raising
diagonal $Q_+$ of (2) has the same matrix element as $A$
multiplied by
$$
 \frac{F_{p-1}(\lambda)}
      {\sqrt{p(p-h)(p-h+1)}\,F_p(\mu)}
 =\frac1{\sqrt{p\,(z-1-c(x))(z-c(x))}} .                       \tag{4}
$$
Indeed $p-1+h=p+(h-1)$, so all common strip factors cancel.
Adding $x$ multiplies $C_{z-1}$ by $(z-c(x))/(z-1-c(x))$.
The single-box rule for $A$ follows by reversing the
[split-strip formula](merge-fixed.md#5-local-circuit-for-each-node).
In (4) no other content or marked type remains.

## 3. Blocks without labels

Every sum of transpositions below is a Jucys–Murphy operator
$J$ that interchanges a designated slot with one of $m$
earlier slots. Average over a uniform earlier slot to encode
$J/m$ at scale one, treating $m=0$ explicitly. The swap can
use a sorted join or a scan. Throughout, a block means the
indicated matrix divided by its normalization in the blank-work
branch of a unitary.

### Adding an edge

From the input choose a uniform pair of holes, insert their
edge and distinguish it. From the output choose a uniform
distinguished edge. The two preparations give $A$ at scale
$h\sqrt{n+1}$. In the common distinguished-edge space apply
the function (4) of $J$ that swaps the distinguished target
with any one of the other $n$ occupied targets. The distinction
follows the **source**. This inserts exactly the desired content.

To see the last assertion, order the old occupied sources
first and the distinguished source last, with the new occupied
target alphabet sorted. For each fixed new pair of masks and
distinguished source, the permutation of $n+1$ edges carries
the right action of $S_{n+1}$ on these slots. Before applying
the function the old permutation has type $\lambda$ for the
first $n$ slots, at each fixed value of the new target. The
distinguished swap sum is the complete transposition sum
less the old one. Projecting onto an output type $\mu$
selects $c_\mu-c_\lambda=c(x)$, where $c_\xi$ is total content.
Forgetting the distinction preserves that complete type.
No choice of Fourier basis is made on the register.

On writing $d=z-1-n=p-k+2h-1$, the normalization is bounded
up to constants by
$$
                 \frac{h\sqrt{n+1}}{\sqrt p\,d}\le 1 .
$$
This uses $h\ge1$, $p>k$. Different input ranks have
orthogonal outputs, so a common constant scale suffices.

### The diagonal from a removal and two mask sums

First, for $n>0$ one has
$$
 \frac{C_z(\lambda)}{C_{z-1}(\lambda)}
   = 1-\frac nz
       \sum_{x\text{ removable}}
           \frac{f^{\lambda-x}}{f^\lambda}\,\frac{1}{z-c(x)}.    \tag{5}
$$
For $n=0$ the ratio is one. To verify (5), set $a_i=\lambda_i-i$
for $1\le i\le b=\ell(\lambda)$. Then
$z C_z/C_{z-1}=(z+b)\prod_i (z-1-a_i)/(z-a_i)$.
The rational function $z(1-C_z/C_{z-1})$ vanishes at infinity.
At $a_i$ its residue is
$(a_i+b)\prod_{j\ne i}(1-1/(a_i-a_j))$.
This is zero at a nonremovable box and equals
$n f^{\lambda-x}/f^\lambda$ otherwise by the hook formula.

To encode the average in (5), order the occupied edges uniformly
and use the reciprocal of $z-J$ at the final occupied slot.
Reverse the ordering preparation. This averages the conjugates
of the function of $J$ under $S_n$. Its action is central, and
the normalized trace by ordinary branching gives (5).

For a marked strip use the occupied slots first and the $h$
holes last. On the target axis, order occupied sources canonically
and list their targets in this order, followed by a uniform
ordering of the missing targets. This is the usual induced
permutation model with the last $h$ target slots symmetric.
Use the sum
$$
        \sum_{i=1}^h \log\left(1-\frac1{z-J_{n+i}}\right).       \tag{6}
$$
The JM sum of functions equals the difference of two central
sums at sizes $k$ and $n$. It commutes with hole permutations
and has eigenvalue the sum of the same functions over
$\gamma/\lambda$. Thus after unpreparing the orderings the
compressed sum is exactly the log of one desired product.
Exchange the axes for the other. The ordered registers need
only be present during one block call. The two products and
(5) commute on the matching space because they are functions
of the indicated joint labels.

## 4. Uniform cost and precision

For all these JM functions the basic inverse is $(a-J)^{-1}$
where $a-m\ge p-k$ and $a\le 2p$. A degree
$\widetilde O(\sqrt{p/(p-k)})$ block with normalization
$1/(a-m)$ follows from
$$
 (a-mu)^{-1}
  =\frac{1+2\sum_{j\ge1} q^j T_j(u)}{\sqrt{a^2-m^2}},
 \qquad q=\frac{m}{a+\sqrt{a^2-m^2}} .
$$
Here $T_j$ is the Chebyshev polynomial and $m>0$. The sum of
absolute weights is the value at $u=1$. The relative tail is
at most $2q^{J_*+1}$ after degree $J_*$, with
$1-q=\Omega(\sqrt{(a-m)/a})$. Ordinary qubitization of
the Hermitian swap average implements the polynomials.
The geometric weights are prepared by binary prefix sums
of geometric series, using a public degree cap, leaving
unused mass on a rejected flag. Alternatively use a linear
number of controlled rotations up to the cap. Arithmetic on
polylogarithmic bit lengths suffices at inverse polynomial
precision in $k,p,1/\epsilon$.

For (4), use the inverse with $a=z-1$ followed by
$(1+(a-J)^{-1})^{-1/2}$ and the factor $1/\sqrt p$.
The inverse normalization is at most $1/2$, so the binomial
series has a bounded absolute weight sum with logarithmic
degree. For (6), the inverse normalization is at most
$1/(p-k+h+1)$. The log series converges geometrically.
Summing over $i$ by a uniform proposal gives absolute
normalization at most $h/(p-k+h)\le 1$. Exponentiating
this block by its Taylor polynomial thus costs only
polylogarithms with constant normalization.

Equation (5) lies in $[1/2,1]$ since $z-n+1\ge 2$.
Each strip product in (3) is at least
$(1-1/(h+2))^h\ge e^{-1}$. Hence the block for (3)
has constant normalization and its spectrum is bounded
away from zero. A bounded polynomial for its positive square
root uses only logarithmic degree up to log factors, by
singular value transformation on this constant interval.


Combining $Q_0$ and $Q_+$ gives a constant-normalization block
at cost $\widetilde O(k\sqrt{p/(p-k)})$. The singular value
cutoff for its polar is $\Omega(\sqrt{(p-k)/p})$. The polynomial
sign construction for the polar thus gives (1). Use an error
squared tolerance in the retained unitary block to control
clean vector error. Inverse polynomial local errors suffice by
telescoping the circuit calls, with polynomially many elementary
operations and queries at all steps used below.

Take a public $P=\lceil k(C L)^C\rceil$ with
$L=2+\lceil\log_2((k+2)/\epsilon)\rceil$, large enough for
the [small-ratio algorithm](merge-local-flow.md). That gives
$U_P$ on the same compressed register in $\widetilde O(k^2)$
gates. Apply the relative gates for $p=k+1,k+2,\ldots,P$
in that chronological order, followed by $U_P$. Their product
telescopes exactly to $U_k$. The shift cost is bounded by
$$
 \widetilde O\left(k\sum_{p=k+1}^{P}\frac{p}{p-k}\right)
       =\widetilde O\left(k(P-k)+k^2\log P\right)
       =\widetilde O(k^2).
$$
Use precision $O(\epsilon/P)$ per shift. With the same start
one may also stop at any requested smaller spectator size
by starting the sequence one above that size. Physical orbit
conversion at the requested endpoint costs one additional
$\widetilde O(p+k)$ total by the
[signed construction](merge-flow.md#6-gate-cost-and-precision).

## 5. Why grouping the shifts into one polar fails

Let $k\le a<b$ and put a subscript on $Q_p$ to denote the
one-step block. Taking the product **before** polar extraction
gives the exact identity
$$
 Q_b Q_{b-1}\cdots Q_{a+1}
   =U_b^\dagger\sqrt{\frac{(a)_N}{(b)_N}}\,U_a .
$$
Its polar is the desired relative gate. Its condition number
is $\sqrt{(b)_k/(a)_k}$. Even restricting $a,b$ to the
interval $[k,2k]$, every factor in the smallest squared
singular value is $1-k/p\le 1/2$, so the condition number is
at least $2^{(b-a)/2}$. This happens already in the uniform
marked sector. It prevents a direct large-step application
of the standard cutoff estimate. It is not a lower bound on
other ways of implementing that polar.

The [physical matrices](../../../experiments/merge_shift.py)
use ordered endpoint swaps and keep the inserted edge distinct
until the last summation. The [tests](../../../tests/test_merge_shift.py)
compare against both degree polars through $k=4$, including
the smallest step $p=k+1$. They check the product orientation
and the exact rational removal identity through $n=12$.
