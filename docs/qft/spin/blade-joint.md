# The optimal half-set read at bounded point degree

15 December 2026. The [phase-insensitive blade](spin-padding.md#the-full-qft-can-forget-the-blade-phase)
need only recover $Y=h^{-1}E$ coherently. Here $n=2m\ge4$ and
$E=\{2,4,\dots,n\}$. Even if every hidden permutation gets its
own phase and retained work, there is a sharp cost for building
the readout from changes of shape of bounded point degree.

* With $t\le m-2$ units of point degree, the best probability of
  recovering the whole half-set is
  $\boxed{\binom{2m}t/\binom{2m}m}$.
* With free sign twists, $t=m-1$ suffices exactly. At this threshold
  the only possible dependence of any successful record **within
  one coset** is a linear combination of the two exterior sorting
  signs. Even an approximate read satisfies a quantitative bound.
* Without free sign twists the binomial formula holds through
  $t=m$. There is a constructive joint circuit attaining it. All
  $t$ point actions are independent and can be placed in **one**
  simultaneous tensor power between quasilinear circuits.

Thus low point degree does not give a shortcut by ignoring signs.
A genuinely collective implementation of high degree might still
have low gate cost. These statements do not imply a superlinear
gate lower bound.

## 1. Model and success criterion

Keep a distinguished physical Young register, with arbitrary
workspace. Free gates preserve its shape and may optionally
also transpose it. A charged operation of degree $a$ can have
a nonzero $\lambda\to\nu$ block only when $[\nu]$ occurs in
$[\lambda]\otimes(\mathbb C^n)^{\otimes a}$, where $\mathbb C^n$
is the point permutation module. One may include transposes of
these blocks in the sign model. This includes arbitrary controlled
joint operations whose coefficients in the hidden basis are
polynomials of degree at most $a$ in the permutation matrix
entries, provided the operation preserves the hidden label.
Indeed products of coefficients are tensor product coefficients.
Constants are allowed by the invariant vector in the point module.

By the [point branching argument](../reductions/mask-phase.md#6-unrestricted-point-tests-and-the-cost-of-composing-them),
on input the trivial Young label, the resulting state after total
charge $t$ lies on shapes
$$
    \mathcal A_t=\{\lambda:\lambda_1\ge n-t\}
       \quad\text{or, with free transpose,}\quad
    \mathcal A_t^\pm=\{\lambda:\max(\lambda_1,\ell(\lambda))\ge n-t\}.
                                                               \tag{1}
$$
Intermediate operations may mix the hidden labels arbitrarily
within these transition rules.

The success test on this input asks whether the answer register
equals $h^{-1}E$ when the final Young register is read in the
hidden basis $|\widehat h\rangle=F_n|h\rangle$. This is a
mathematical test only. For a circuit preserving each hidden
label on fresh work, it is exactly the uniform average success
of the [full-QFT decoder](spin-padding.md#average-accuracy-can-suffice-if-the-hidden-label-is-preserved).
Without that preservation the test still bounds overlap with
**any** exact read on the trivial input. If the best success is
$p$, clean vector error to such a read is at least
$\sqrt{2-2\sqrt p}$ by Cauchy–Schwarz. The constructions below
attain the same success on each $h$ and the same error bound
in operator norm, allowing the target phases to be chosen.

## 2. Compress the shape projector to a coset

Let $K=S_E\times S_{E^c}$, $L=\binom{2m}m$. Let $P$ be the
central projector for the chosen shape set $\mathcal A$, and
$Q_Y$ the projector onto $h^{-1}E=Y$. For each possible output
$Y$, the squared norm of $Q_Y P$ equals the norm of $Q_Y P Q_Y$.
The latter norm is independent of $Y$ by right translation.
Summing over orthogonal answer registers therefore bounds the
success test by this common norm.

The compression on $Y=E$ is central convolution on $K$.
On the block $[a]\boxtimes[b]$ for $a,b\vdash m$ it has eigenvalue
$$
       p_{a,b}(\mathcal A)=
       \frac{\sum_{\lambda\in\mathcal A}d_\lambda c_{a,b}^\lambda}
            {L d_a d_b}.                                      \tag{2}
$$
Indeed the kernel on $K$ is the restriction of
$\sum_{\lambda\in\mathcal A}d_\lambda\chi_\lambda/(2m)!$,
and character orthogonality gives (2). Its multiplicity in this
compression is $(d_a d_b)^2$. This is the induced dimension ratio
in [Copeland and Pommersheim, Theorem 5.1](https://arxiv.org/pdf/1812.09428#page=15)
for ordinary coset identification. The compression proof also
allows the intervening physical shape-preserving operations of §1.
We evaluate the maximum and eigenspaces here.

### A shuffle bound for a long row

Consider the probability distribution in (2) before restricting
$\lambda$. Choose a fixed insertion tableau of shape $a$ on
$1,\ldots,m$ and a fixed one of shape $b$ on $m+1,\ldots,2m$.
Choose independently uniform permutations with those insertion
tableaux and shuffle them uniformly. The resulting insertion shape
has the stated law. By the
[shuffle Littlewood–Richardson rule of Duchamp, Hivert and Thibon, Proposition 3.12](https://arxiv.org/pdf/math/0105065#page=17),
the shuffles of the two Knuth classes are a union of exactly
$c_{a,b}^\lambda$ insertion classes of shape $\lambda$, each
of size $d_\lambda$. Every shuffled permutation has a unique
decomposition into the two words and their interleaving.

For any fixed interleaving, sorting both words increasingly can
only **increase** the length of a longest increasing subsequence.
All selected letters in the first alphabet must already precede
all selected letters in the second. The same selected positions
still work after sorting. By Robinson–Schensted the length is
$\lambda_1$. Thus the best pair for a long-row event is two
rows. Their induction contains $(2m-j,j)$ once each by Pieri,
so for $0\le t\le m$
$$
   \max_{a,b}p_{a,b}(\mathcal A_t)
   =\frac{\sum_{j=0}^t[\binom{2m}j-\binom{2m}{j-1}]}{L}
   =\frac{\binom{2m}t}{L}=:q_t .                             \tag{3}
$$
Use $\binom{2m}{-1}=0$. The column analogue follows by transposition.

For $t\le m-2$ no fixed pair $a,b$ can contribute to both
the long-row and long-column events, even through different
constituents. The corresponding maxima are bounded by
$a_1+b_1$ and $\ell(a)+\ell(b)$, whose sum is at most $2m+2$.
Both thresholds are at least $m+2$. This proves (3) also with
free transpose in this range. In particular, putting $t=m-r$,
$$
 q_t=\prod_{i=0}^{r-1}\frac{m-i}{m+1+i}
       \le \exp[-r^2/(m+r)] .
$$
Fixed nonzero success needs $t\ge m-O(\sqrt m)$. At $m-2$ the
exact loss is $(4m+2)/((m+1)(m+2))$.

## 3. Rigidity when the last point is saved

At $t=m-1$ with free transpose both thresholds equal $m+1$.
If a pair contributes to both events then both diagrams must
be hooks and
$$
         a=(u,1^{m-u}),\qquad b=(m+1-u,1^{u-1}) .
$$
At $u=1,m$ these are the opposite row and column. Each induces
only the two balanced hooks by vertical Pieri, so the eigenvalue
is one.

For $2\le u\le m-1$ write $D=\binom{m-1}{u-1}=d_a=d_b$.
On the maximal first row $m+1$ we have
$c_{a,b}^{(m+1,\tau)}=c_{\bar a,\bar b}^{\tau}$ where bars delete
the first row. Indeed the top skew row consumes all $b_1$ ones
of an LR filling, and subtracting one from the remaining entries
gives exactly the shorter filling. Conversely the original
ballot requirement for ones and twos holds since $b_1\ge b_2$.
The two shorter shapes are columns, of combined size $m-1$.
Induction and recording the entries of the first row give
$$
 \sum_\tau d_{(m+1,\tau)} c_{a,b}^{(m+1,\tau)}
   \le\binom{2m}{m+1}\sum_\tau d_\tau c_{\bar a,\bar b}^{\tau}
   =\binom{2m}{m+1} D .
$$
The column estimate is identical. Together these contribute
at most $2m/((m+1)D)\le m/(m+1)$ in (2). For all pairs contributing
to only one event (3) already gives this bound. Equality holds
for the pair of rows. Thus the largest eigenvalue off the two
opposite characters is **exactly** $m/(m+1)$.

For an exact phase-insensitive read write the retained records
including phases as $z_h$. On each coset there must exist fixed
vectors $u_Y,v_Y$ such that
$$
      z_h=\eta_E(h)u_Y+\eta_{E^c}(h)v_Y,
               \qquad Y=h^{-1}E,                              \tag{4}
$$
where $\eta_I$ is the sorting sign of the list of preimages of
$I$ in target order. These are exactly the two character lines
on a coset, up to constant signs. For the approximate version
let $S$ project onto these lines with arbitrary work, separately
in each correct answer sector. For a reachable unit vector $w$
and the correct-answer projector $Q$,
$$
        \|(Q-S)w\|^2\le m\|(I-Q)w\|^2 .
$$
In fact $S$ lies inside the reachable shape projector, and the
compression on the orthogonal complement has norm at most
$m/(m+1)$. Apply this to $(I-S)w$ and rearrange. Equivalently,
if an ideal target is within vector error $\epsilon$ of a
reachable state, its squared norm off (4) is at most
$(m+1)\epsilon^2$ by projection onto the forbidden shapes.
The phase freedom thus has a precise restriction at this budget.

## 4. One parallel point action attains the bound

Here a point action is the in-place oracle
$|\widehat h,i\rangle\mapsto|\widehat h,h^{-1}(i)\rangle$.
It has point degree one. A circuit using a copied lookup and
its inverse in place of this oracle should charge their actual
costs. The [point split](../reductions/point-hook.md#1-one-hidden-image-in-full)
and its forward analogue give a candidate $\widetilde O(n)$
implementation of one in-place action by writing the answer
and erasing the address. This leaves quadratic cost if applied
independently to $\Theta(n)$ slots.

Let $W_k$ be the positive [binary word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
on $k$-subsets of $[2m]$, $0\le k\le m$. Its output is the
multiplicity-free sum of the Young carriers $(2m-j,j)$ for
$j\le k$. For the $m$-slice let $P_t$ project to $j\le t$.
The diagonal of $P_t$ in the subset basis is $q_t$ by transitivity
and dimension. On the trivial work input prepare
$$
                   W_m P_t|E\rangle/\sqrt{q_t}.
$$
Identify these labels with the whole $t$-slice in Young
coordinates. Apply $W_t^\dagger$, the simultaneous preimage
action on $t$ points, $W_t$, then $W_m^\dagger$ using the same
Young labels. At the simultaneous action, expand a subset to
a uniform superposition of its $t!$ distinct orderings. The
inverse expansion works after the action because permuting
the alphabet maps uniform orderings to uniform orderings.
All auxiliary permutations erase by ranking and sorting.
This takes $\widetilde O(n)$ work by the
[permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).

Both word transforms use the same Young matrices. Therefore
the result is exactly
$$
          |\widehat h\rangle\, P_t|h^{-1}E\rangle/\sqrt{q_t} .
$$
Its correct amplitude is $\sqrt{q_t}$ with positive sign on
every column. At $t=m$ the read is exact. At $t=m-1$ with free
transpose instead start at the exterior vector $|E\rangle$
and use the [two-hook conversion](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle).
Separate the constant mode, transpose the second hook to the
first, and supply the compensating controlled permutation sign
by signed tableau transposition on the physical register. Both
branches now require just the action on the $(m-1)$st exterior
power of the zero-sum point space. Convert to point modes and
expand to alternating ordered tuples. The same $m-1$ parallel
point actions, followed by the inverse conversions, return
$\eta_E(h)|h^{-1}E\rangle$. This attains (4) with one line.

### Preparing the truncated starting vector

There is no rejection by $q_t$, even for exponentially small
$q_t$. Start with the last $m$ positions as the subset. In
the positive Pieri convention its $j$ block is the positive
invariant line for the split at $m$, weighted by
$\sqrt{d_{(2m-j,j)}/L}$. After truncation prepare $j$ in
descending order from $t$. Conditional on not yet stopping,
continue below $j$ with probability $j/(2m-j+1)$, otherwise
stop at $j$. Telescoping gives exactly the desired weights
squared with denominator $\binom{2m}t$.

The line starts with $m$ boxes in row one and the remaining
horizontal strip on two rows. The [first-box product](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
prepares the positive suffix one cell at a time. Its remaining
contents form at most two intervals, so the products telescope
to endpoint ratios, including forbidden moves of weight zero.
The emitted prefix determines the two counts and reverses the
updates. Finally realize the public permutation taking the
last half to $E$ by $W_m^\dagger$, a permutation of the explicit
binary word and $W_m$. No long Young action is assumed.
All these steps cost $\widetilde O(n)$ using the binary word
circuit, with inverse-polynomial error shares per rotation.
A gate hybrid on unitaries bounds clean error including
adjoints. The probability $q_t$ never enters the precision cost.

## 5. Implication for a joint implementation

The construction with $t$ points is an optimal compression in
this model. It has quasilinear work outside the single tensor
power. It does not compile that tensor power at quasilinear
cost. For example the sign-free version at $t=m$ already
asks for the exact half-set action on the sorted orbit, and
the $m-1$ version can only exploit the two sign lines above.
To go beyond this model a low-gate circuit could effect large
changes of shape jointly. The point-degree count gives no cost
for doing that.

The [reference](../../../experiments/blade_joint.py) and
[checks](../../../tests/test_blade_joint.py) verify (2) by an independent
coset compression of the Young matrix at sizes four and six.
They also check the exact LR spectrum through size fourteen,
the top-row estimate for the interior hooks, the reverse
probabilities, and the whole residual subset vector using
the local Pieri stream through size eight.

## 6. A weaker joint probe with a short second row

The optimal exact-word probability hides a useful distinction.
For $1\le t\le m$ it suffices to supply the hidden inverse action
on a **fixed vector spanning two adjacent two-row sectors**
with a common phase. With fixed padding a **single** two-row
sector also suffices. In either case the number of probes per
column is $O((n/t)\log(n/\epsilon))$. Taking
$t=n/\operatorname{polylog}(n)$ would preserve the quasilinear
target despite exponentially small whole-word success in (3).

Let $P^{(j)}$ select $(n-j,j)$ in the $m$-slice and put
$u_j=P^{(j)}|E\rangle/\|P^{(j)}|E\rangle\|$. These unit vectors
are the invariant lines of $K$, with phases specified by positive
overlap at $E$. They can be prepared as in §4. For a measured
subset write $Y_i=+1$ on the subset and $-1$ outside it,
and similarly $e_i$ for $E$. On the slice let $X$ multiply by
$x=n^{-1}\sum_i e_iY_i$. In this invariant basis
$$
 X u_j=\beta_j u_{j-1}+\beta_{j+1}u_{j+1},\qquad
 \beta_{j+1}^2=
 \frac{(n-2j)^2(j+1)(n-j+1)}{n^2((n-2j)^2-1)}
                   \quad(0\le j<m),                           \tag{5}
$$
with nonnegative entries and $\beta_0=\beta_{m+1}=0$.

Indeed $X$ preserves the invariant space and has point degree one,
so it couples only neighboring levels or the same level. Subset
complement commutes with the group and acts as a scalar on
each multiplicity-free level. It negates $X$, ruling out the
diagonal. Set $d_j=\binom nj-\binom n{j-1}$. The $+1$ eigenvector
$|E\rangle$ has entries $\sqrt{d_j/L}$, giving
$$
 \beta_{j+1}\sqrt{d_{j+1}d_j}
   =\sum_{i=0}^j(-1)^{j-i}d_i
   =\binom nj(n-2j)/n ,
$$
which proves (5).

**Two sectors.** Use $(u_{t-1}+u_t)/\sqrt2$, then the hidden
inverse permutation on the subset space. The overlap score
relative to the hidden answer has expectation $\beta_t$.
By exchangeability and balance, each returned bit agrees with
its target with probability $(1+\beta_t)/2$. Since
$\beta_t^2\ge t/(2n)$, a majority of the stated number of
fresh probes recovers all bits except with inverse-polynomially
small failure, with the polynomial chosen for the tolerance.
Within the invariant span through $t$ this mean score is within
a factor two of optimal, since the absolute row sum of the
compressed matrix is at most $2\beta_t$ by (5). The two sectors
need their relative phase, although any overall phase is allowed.

**One sector and fixed anchors.** Instead use only $u_t$.
Now the mean vanishes and
$$
        \alpha=\mathbb E[x^2]=\beta_t^2+\beta_{t+1}^2 .
$$
This is the [single-sector law in the weak prediction reduction](blade-weak.md#6-a-single-two-row-sector-of-adjustable-width).
With that note's $k=m$, its variable is $mx$, and its recurrence
coefficient satisfies $b_t=m^2\beta_t^2$. Its sign-based
orientation uses a fourth moment. The weighted estimator below
uses the second moment alone and also works for its
[exchangeable second-moment condition](blade-weak.md#a-second-moment-condition-for-records-with-actual-bit-errors).
It lowers the number of probes from order $1/\alpha^2$ to
order $1/\alpha$, apart from logarithms.

To keep dimensions clear, now take the preceding $n=2m$ as
the padded size for an even active problem of size $m$. Apply
[Fourier extension](../growth/fourier-extension.md) once so the last
$m$ labels are fixed points. On each record define
$$
    R=m^{-1}\sum_{a>m} e_a Y_a .
$$
The last labels are known anchors, half in each sign class.
The hidden sign at active position $i$ is $s_i=e_{h(i)}$.
For distinct positions the correlation of $s_iY_i$ and $s_jY_j$
(here the expectation of their product) is
$c=(m\alpha-1)/(m-1)$ in the same class and $\alpha$ across
classes. To see this, sum the products within each class and
across the two classes, using balance. Hence for $\alpha\ge2/m$,
$$
   \mathbb E[s_i Y_i R]=(c+\alpha)/2\ge 3\alpha/4,\qquad
   \mathbb E[R^2]\le1/m+\alpha\le3\alpha/2 .
$$
In particular $t\ge8$ suffices by (5). Average $Y_i R$ over
$\lceil32/\alpha\rceil$ independent records and take its sign.
Chebyshev gives error below $1/8$. A majority of
$O(\log(n/\epsilon))$ independent groups suffices for all
positions and columns by the binomial tail and a union bound.
The score is an integer sum up to the common denominator, so
computing it and using it for every position fits a quasilinear
scan per record.

Use the [matched code columns](spin-padding.md#6-a-single-fixed-blade-and-its-relation-to-the-alternating-phase)
on the active positions only. Every conjugation fixes the anchors.
Retain all records, decode the permutation, apply the controlled
action to the external data and undo everything including
extension. For each hidden block the wrong records have squared
norm at most the classical failure probability. The inverse
read costs at most twice its square root in clean error by the
same argument as for the original blade. Choose the union bound
below $(\epsilon/16)^2$ and budget synthesis separately.
Arbitrary phases and work attached to measured records cancel.
The single-sector assumption can thus be weakened to just this
output law with a reversible implementation.

The resulting charge is
$\widetilde O((n/t)(n+C_t))$ for probe cost $C_t$.
The single-sector version needs only the orbit of one specified
vector in $[(n-t,t)]$, as opposed to all of its matrix columns.
The simultaneous $t$-point implementation in §4 supplies that
orbit algebraically. It still needs a fast joint circuit to
reach the claimed target.
