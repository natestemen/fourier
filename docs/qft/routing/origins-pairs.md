# The spectrum of the odd-comparison phase

The [one-bit reduction](origins-major.md) suggests a concrete first
test. What must the desired gate do to the trivial block?

Let $n=2m$, $f(g)=(-1)^{\operatorname{maj}(g)}$ and
$$
  |f\rangle=\frac1{\sqrt{n!}}\sum_g f(g)|g\rangle,\qquad
  p_\lambda=\|\Pi_\lambda |f\rangle\|^2 .
$$
Here $\Pi_\lambda$ is the isotypic projector for either regular
action. These are also the shape probabilities after applying the
phase to the uniform column in the hybrid encoding. Write
$\ell(\lambda)$ for the number of rows.

* The Fourier matrix of $|f\rangle$ in **every** shape has rank
  at most one.
* With probability $1-\exp(-\Omega(n^{1/3}))$ the shape has
  $\Theta(n^{1/3})$ rows.
* The probability of at most two rows is asymptotic to
  $(16/\pi^2)(8/\pi^2)^m$. A two-row circuit would lose almost
  all the norm even on the trivial block.

These are deductions about the target phase. A fast circuit for
applying it in the hybrid encoding is still missing.

## 1. Exact tensor model

Embed the regular representation in $L^2([0,1]^n)$ via
$$
    |g\rangle\ \longmapsto\
      \sqrt{n!}\,\mathbf 1\{\text{the rank of }x_i
                               \text{ among the }x_j\text{ is }g(i)
                               \text{ for every }i\}.
$$
All ordering chambers have equal volume. Coordinate permutations
intertwine the right regular action with ordinary tensor slot
permutations. The image of $|f\rangle$ is simply $A^{\otimes m}$
for the unit antisymmetric pair
$$
                    A(x,y)=\operatorname{sgn}(y-x).             \tag{1}
$$
This embedding is used for analysis only.

The stabilizer of the unordered matching of consecutive pairs is
$H=S_2\wr S_m$. It acts on this vector by the sign character,
as flipping a pair negates the function and exchanging pairs
fixes it. The permutation representation on matchings is
multiplicity free. Indeed the orbit of two matchings is determined
by the lengths of their alternating cycles, counting a common edge
as length two. Each orbit is unchanged under exchanging the two
matchings. Thus all matrices in the commutant are symmetric.
Their products are symmetric too, so they commute. Twisting by
the sign preserves multiplicity freeness. By reciprocity
$\dim\operatorname{Hom}_H(\operatorname{sgn},[\lambda])\le1$,
giving the claimed rank bound on the right index. The left
vector and even the phases between blocks still have to be found.

## 2. The number of rows

Separate the first and second endpoints of every pair. On the
first $m$ endpoints the reduced state is $\rho^{\otimes m}$
for $\rho=AA^\dagger$, viewing (1) as a real integral kernel.
Integrating $e^{(2s+1)\pi i y}$ against this kernel gives
$-2e^{(2s+1)\pi i x}/((2s+1)\pi i)$. These exponentials for
$s\in\mathbb Z$ are a complete orthonormal basis. The resulting
probability list $w$ consists of
$$
           \frac4{\pi^2(2s+1)^2},\qquad s=0,1,\ldots,
                       \quad\text{each twice}.                  \tag{2}
$$

Measure just the first endpoints' shape $\mu$. Its law is the
shape of a word of $m$ independent letters with probabilities
$w$ under Robinson–Schensted–Knuth insertion. Indeed, the trace
on the $\mu$ block is $d_\mu s_\mu(w)$ by Schur–Weyl duality.
The two factors count standard recording tableaux and weighted
semistandard insertion tableaux. This finite-alphabet argument
passes to (2) by truncating and normalizing the list, then taking
the trace-norm limit at fixed $m$. See [O'Donnell and Wright on
weak Schur sampling](https://arxiv.org/pdf/1612.00034#page=5).
The number of rows is the longest strictly decreasing subsequence
length. Break ties in occurrence order and apply
[Schensted's permutation theorem](https://math.mit.edu/~rstan/papers/history.pdf#page=4).
This tie rule preserves the insertion shape and prevents ties
within a decreasing subsequence.

For $r\ge1$ the probability that a specified subsequence of
length $r$ decreases strictly is the elementary symmetric
function $e_r(w)$. By the [cosine product](https://dlmf.nist.gov/4.22#E2),
$$
  \prod_j(1+w_j z)=\cosh^2\sqrt z,
  \qquad e_r(w)=\frac{2^{2r-1}}{(2r)!}.
$$
Consequently
$$
 \Pr(\ell(\mu)\ge r)\le {m\choose r}e_r(w)
                  \le (e^3m/r^3)^r.                           \tag{3}
$$
In particular $r=\lceil4m^{1/3}\rceil$ suffices for the upper
tail. For the lower tail take $r=\lfloor m^{1/3}\rfloor$.
Use $r$ disjoint consecutive blocks of length $\lfloor m/r\rfloor$.
Give each block a different letter from the $r$ heaviest letters,
in descending alphabet order. Every such letter has probability
at least $c/r^2$ for an absolute $c>0$. The independent events
that each block contains its designated letter have probabilities
bounded below by a positive constant. Except with probability
$\exp(-\Omega(r))$ there are $\Omega(r)$ successful blocks by
the Chernoff bound. These blocks give a decreasing subsequence.

The second endpoints' shape $\nu$ has the same marginal law.
Both subgroup shape measurements commute with the full shape
measurement. On their joint support Littlewood–Richardson
restriction implies
$$
  \max(\ell(\mu),\ell(\nu))\le\ell(\lambda)
                            \le\ell(\mu)+\ell(\nu).
$$
Indeed both diagrams fit inside $\lambda$, and the first
column of $\lambda/\mu$ must be strictly increasing in letters
from $1$ through $\ell(\nu)$. No independence of $\mu$ and $\nu$
is needed. This proves the cube-root claim and gives
$\Pr(\ell(\lambda)\ge2r)\le 2(e^3m/r^3)^r$.

## 3. Exact two-row mass

Only $\lambda=(m,m)$ can contribute among diagrams with at
most two rows. Indeed all such diagrams occur in the tensor
power of a qubit. Imposing antisymmetry inside each pair there
leaves just the line
$u=\phi^{\otimes m}$, $\phi=(|01\rangle-|10\rangle)/\sqrt2$.
It transforms by $\det^m$ on the unitary side, hence lies in
$(m,m)$, and spans the sign line of $H$ there.

Set $v=A^{\otimes m}$. The character projector gives
$$
 p_{(m,m)}=d_{(m,m)}\mathbb E_g
       \chi_{(m,m)}(g^{-1})\langle v,g v\rangle
     =d_{(m,m)}\|\operatorname{Sym}_{2m}(A\otimes\phi)^{\otimes m}\|^2.
                                                               \tag{4}
$$
To see the second equality, substitute $gh$ for $g$ and average
over $h\in H$. The sign from $h v$ puts the rank-one sign
projector into the character trace. This replaces the character by
$\langle u,g^{-1}u\rangle=\langle u,g u\rangle$, since everything
is real. The common permutation now acts on the $2m$ composite
slots, each with a real variable and a qubit.

The pair $T=A\otimes\phi$ is a real symmetric Hilbert–Schmidt
kernel. In a real eigenbasis write $T=\sum_i t_i |i,i\rangle$.
The squared eigenvalues are $2/(\pi^2(2s+1)^2)$, each four times
for $s\ge0$, by (2) and the maximally mixed qubit marginal.
For occupation counts $r_i$ of pairs, there are $m!/\prod_i r_i!$
equal terms after symmetrization. The squared norm of one such
symmetrized basis list is $\prod_i(2r_i)!/(2m)!$. Distinct
occupations are orthogonal. Expanding the binomial series gives
$$
 \|\operatorname{Sym}_{2m}T^{\otimes m}\|^2
  =\frac{(m!)^2}{(2m)!}[x^m]\,\prod_i(1-4t_i^2 x)^{-1/2}.
$$
The product converges near zero since $\sum t_i^2=1$.
Use the cosine product again and $d_{(m,m)}={2m\choose m}/(m+1)$
to obtain
$$
  \boxed{\displaystyle p_{(m,m)}=\frac1{m+1}[x^m]\,\sec^2\sqrt{2x}
           \ \sim\ \frac{16}{\pi^2}\left(\frac8{\pi^2}\right)^m.}
                                                               \tag{5}
$$
At the nearest pole $x_0=\pi^2/8$ the leading term is
$(16/\pi^2)(1-x/x_0)^{-2}$. Subtracting its full principal part
leaves an analytic function up to the next pole at $9x_0$.

| Letters $n$ | 4 | 6 | 16 | 32 | 64 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Probability | $8/9$ | $34/45$ | 0.2853 | 0.05464 | 0.001925 | $4.416\times10^{-5}$ | $1.221\times10^{-9}$ |

The [exact coefficient calculation](../../../experiments/origins_major.py)
uses series division. [Tests](../../../tests/test_origins_major.py)
compare (5) and the rank bound with dense transforms through six letters.

## 4. How much transfers to other inputs?

Let $f_{<2r}$ be obtained by removing all Fourier blocks with
$2r$ or more rows. For an input with group-coordinate probabilities
$q(g)\le K/n!$, including a purification with a reference, replacing
multiplication by $f$ by multiplication by $f_{<2r}$ incurs squared
error at most
$$
 \sum_g q(g)|f(g)-f_{<2r}(g)|^2
       \le K\Pr(\ell(\lambda)\ge2r)\le 2K(e^3m/r^3)^r.           \tag{6}
$$
In particular $K=1$ for any right-invariant density matrix,
including a fixed left state in one shape tensored with the
maximally mixed right index. This is the input average used in
[the hybrid reduction for fixed cuts](frame-bridge.md).
For arbitrary unit vectors supported in one shape $\tau$,
$K=d_\tau^2$ suffices by the diagonal entries of its isotypic
projector. This latter loss may be very large.

On input shape $\tau$ the truncated product has support on shapes
of height at most $(2r-1)\ell(\tau)$. Products of matrix
coefficients come from tensor products. Realize the two Specht
modules in tensor powers on alphabets of sizes $2r-1$ and
$\ell(\tau)$ and pair the corresponding slots. Schur–Weyl
duality gives the height bound on the product alphabet. Thus (6)
also bounds leakage of the true product beyond this height.

There are two gaps between (6) and a circuit. The truncated multiplier
may fail to have modulus one and we have no implementation of it on
the hybrid code. Also, a routing choice correlated with $g$ may
destroy the flat diagonal needed at a later comparison. Uniform
clean error in the [adaptive decoder](origins-major.md) is a
stronger requirement than this one-input estimate.
