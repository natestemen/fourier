# A quadratic obstruction for local implementations of the fixed swap

The [collective spin swap](square-spin.md#4-transfer-all-the-copy-axes-at-once)
can move a shifted prefix by a linear number of boxes in one use.
This remains true for a **single fixed alternating Clifford product**.
Thus even allowing arbitrary operations on the spins, phases and
work registers, a circuit that changes the tableau only by adjacent
exchanges needs $\Omega(m^2)$ such exchanges for either target.
The error can be any fixed operator norm error below one.

Here $m=p^2$ with even $p$ and the shifted shape is
$\beta=(2p-1,2p-3,\ldots,1)$. The same result applies to
[bounded-aspect rectangles](rectangle-spin.md) with the corrected
axes. Section 5 also treats the second use on the converter's
promised inputs. The proof leaves the first, square-isotype use
by itself open. It does not apply to circuits that can rewrite
widely separated tableau entries at low cost.

## 1. A rare prefix that the swap can erase

By the [Clifford factorization](square-spin.md#2-the-remaining-ordinary-representation-has-to-be-square)
the shifted carrier and spectator are abstractly
$B\otimes [R]\otimes L$, with $B$ the spin of the $D$ axes,
$R=(p^p)$, and shifted action $S_i(D)Z_i$ with $Z$ ordinary
on $[R]$. The fixed swap exchanges $B$ and the supplied spin
up to known axis conventions, acting trivially on $[R]\otimes L$.
Supplying a maximally mixed spin therefore depolarizes $B$ after
discarding the supplied register. We use the factorization only
to specify a worst-case input.

Take $h=4\lfloor p/4\rfloor$, $k=h(h+1)/2=\Theta(m)$,
and $\Delta=(h,h-1,\ldots,1)$ ordinary. Write $\delta$ for the
same parts drawn shifted. Restrict $[R]$ to $[\Delta]$ on the
first $k$ letters by fixing a legal ordinary suffix. The first
$k$ spin axes use the basic spin $A_k$ on $k/2$ qubits.
The remaining spin contributes only a common parity sign to
the prefix generators. Both signs give the same shifted shape
projectors because they leave the squared shifted JM operators
unchanged. By the [shifted prefix rule](mixed-spin.md#2-a-prefix-compatible-shifted-convention)
these are precisely the projectors onto the shapes of the first
$k$ cells of the physical shifted tableau.

On $A_k\otimes[\Delta]$ the $\delta$ projector is nonzero.
Indeed $A_k\otimes V_\delta$ consists of copies of $[\Delta]$
by the [staircase identity](mixed-spin.md#1-the-two-maps), so
tensor reciprocity and $A_k\simeq\overline A_k$ give the claim.
Choose the normalized $\delta$ projector as input on these factors,
with the tail spin and $L$ maximally mixed. Its marginal on
$[\Delta]$ is maximally mixed by irreducibility. Consequently the
output prefix distribution after swapping with a maximally mixed
spin is exactly that of the maximally mixed state on
$A_k\otimes[\Delta]$.

## 2. Exponentially little mass near the staircase

Write $d=2^{k/2}$ and $f=f^\Delta=2^{k-h}g^\delta$, where $g$
counts shifted tableaux. For any strict $\tau\vdash k$, the
fraction of $A_k\otimes[\Delta]$ of shape $\tau$ satisfies
$$
 \Pr(\tau)\le\frac{(\dim V_\tau)^2}{f^2}
       =2^{-k+2h}\left(\frac{g^\tau}{g^\delta}\right)^2 .
$$
For each spin irrep $D$ of that shape its multiplicity equals
the multiplicity of $[\Delta]$ in $\overline A_k\otimes D$,
at most $d\dim D/f$. Multiply by $\dim D$, sum over distinct
constituents of $V_\tau$, and divide by $df$.

Here is a uniform estimate for nearby shapes. Pad $\tau$ with
zeros to length $h$, which suffices by strictness. Put
$e_i=|\tau_i-\delta_i|$ and $d_1=\sum_i e_i$, the size of the
symmetric difference of the two shifted diagrams. By the shifted
hook formula,
$$
 \frac{g^\tau}{g^\delta}
  =\prod_i\frac{\delta_i!}{\tau_i!}
   \prod_{i<j}\frac{r(\tau_i,\tau_j)}{r(\delta_i,\delta_j)},
 \qquad r(x,y)=\frac{x-y}{x+y},\quad r(0,0)=1 .
$$
The factorial factor is at most one by convexity of $\log(t!)$.
Indeed $\tau$ majorizes $\delta$ since $\tau_i-\delta_i$ is
nonincreasing through the positive rows of $\tau$ and the sum
through those rows is nonnegative.

For $j-i\le h/256$ each log ratio is at most
$\log(2h/(j-i))$. The sum over these pairs is at most
$(h^2/256)\log(512e)$ by integral comparison. For larger
separations the log ratio is at most $2(e_i+e_j)/(j-i)$.
To see this, increase the first argument by $e_i$ and decrease the
second by $e_j$ down to a minimum of zero. These changes only
increase the upper bound and the two partial derivatives of
$\log r$ stay bounded in magnitude by $2/(j-i)$ along this path.
The bound includes pairs of padded zeros. The sum for these larger
separations is at most $512d_1$. Thus for $d_1\le k/8192$,
$$
 \log(g^\tau/g^\delta)\le
 k\left(\frac{\log(512e)}{128}+\frac1{16}\right)
 <\tfrac14 k\log 2 .
$$
There are at most $(k+1)^h=\exp(o(k))$ possible shapes. Hence
the probability of the entire ball $d_1\le k/8192$ after the
swap is at most $\exp(-\Omega(k))$.

## 3. A single fixed mask has the same effect

Instead apply a uniformly random ordered blade $D_I$ on the first
$k$ axes. Averaging conjugation by this orthogonal operator basis
depolarizes $A_k$, giving exactly the same prefix distribution.
All masks of a given weight have equal probabilities for the ball
test, since both the input and the test commute with the first
$k$ shifted letters and conjugation takes blades to permuted
blades up to sign. Weight $k/2$ has probability at least $1/(k+1)$.
Conditioning on that weight therefore still gives exponentially
small mass to the ball. All additional axes with index greater
than $k$ commute with the prefix generators by covariance, so
appending them preserves the test. In particular the result holds
for the fixed mask of even positions, regardless of overall phase.

## 4. Cost in the tableau path

Let $C_j(t)$ be the set of cells in the first $j$ positions of a
tableau word $t$. Give two words the distance
$$
 \mathcal D(t,t')=\sum_{j=1}^m |C_j(t)\triangle C_j(t')|.
$$
A gate that preserves the tableau has zero cost in this metric.
A gate supported on unchanged words and arbitrary single adjacent
exchanges has cost at most two, even if its choice of position
is coherent. More generally charge each gate the maximum distance
between words it connects with nonzero amplitude. By the triangle
inequality a circuit has zero matrix elements beyond its total
charge. This statement permits arbitrary spin and ancilla data at
each step, and even intermediate nonstandard orderings of the cells.

For an input with prefix $\delta$ and any output outside the ball,
the $k$th summand exceeds $k/8192$. Its value can change by at
most two per step of $j$, so $\Omega(k)$ consecutive summands
are each $\Omega(k)$. Thus the required charge is $\Omega(k^2)$.
Below this threshold the circuit stays inside the ball with
certainty, whereas the target escapes with probability
$1-\exp(-\Omega(k))$. The probability gap lower bounds trace
distance on this input and hence the clean operator error.

This rules out direct products of adjacent shifted generators,
terminal operations diagonal in the tableau, and arbitrary coherent
combinations of such steps at quasilinear cost. A nonlocal
permutation or simultaneous rewriting of tableau records can have
much larger charge than its elementary gate count. The argument
does not give an unrestricted gate lower bound.

## 5. The promised insertion and any one-sided replacement

In the [second use of the swap](square-spin.md#5-obtaining-the-square-converter)
the old spin $B$ is Bell paired with $A$. It is maximally mixed
and independent of the ordinary carrier $[R]$. The prior steps
intertwine on $[R]$, so they preserve its state, including any
entanglement with the supplied spin $Y$, up to a fixed copy state.
Prepare $Y$ and $[R]$ jointly in the rare input of §1, compensating
the known change of spin axes on $Y$ before insertion. The
initial shifted prefix then lies inside the ball with probability
at most $\exp(-\Omega(k))$ by §2. After insertion the prefix is
exactly $\delta$. A circuit of subquadratic charge cannot carry
any amplitude from outside the ball to $\delta$ by §4. The
projection norm of the small initial component bounds the final
amplitude there, even with coherent interference. Thus the same
lower bound applies on the promised insertion domain, for any
fixed clean error below one.

More generally, allow arbitrary preprocessing of the ordinary
input $[R]$ before $Y$ arrives, including an arbitrary initial
tableau. Then require any one-sided intertwiner
$[R]\otimes\overline A_m\to V_\beta\otimes{\rm work}$, with
the action trivial on the work. Use the same rare input after
matching spin conventions, and compare it with the product of
its ordinary marginal and a maximally mixed $Y$. Both ordinary
marginals agree, so the preprocessed tableau distributions agree.
In the desired output the first input has prefix $\delta$ and
the second has exponentially small probability in the ball.
This holds in any copy basis by intertwining the squared shifted
JM projectors on the first $k$ letters.

Let $a$ be the common probability of starting within distance
$k/16384$ of $\delta$ at prefix $k$. At subquadratic charge, the
first input can finish exactly at $\delta$ with probability at
most $a$. The second can finish outside the original ball with
probability at most $1-a$. Both statements follow by the same
projection and path argument. For operator error $\eta$ we must
therefore have $1-\eta\le a\le \eta+\exp(-\Omega(k))$ by trace
distance. This excludes every fixed $\eta<1/2$ and also gives
an $\Omega(m^2)$ bound on the charge **after** $Y$ arrives,
even if the initial tableau preparation is free.

## 6. Exact weight of the odd-frequency sector at insertion

The odd-frequency description of the first use holds on the
ordinary $R$ isotype. On **every** promised second input that same
isotype has squared norm exactly $2^{p-m}$ for the new pair of
spins. This statement needs no locality restriction. It holds for
every even $p$ and $R=(q^p)$ with $q\ge p$, $m=pq$.

Suppress the trivial factor $L$. At insertion $B$ is maximally
mixed and independent of $Y\otimes[R]$ after tracing the old
Bell partner. Put $d=2^{m/2}$. Let $P_\nu$ denote the ordinary
isotype projector on $Y\otimes B\otimes[R]$, with $Y$ carrying
the conjugate basic lift and $B$ the basic lift. Then
$$
 \frac{\operatorname{Tr}_B P_\nu}{d}
  = \frac{f^\nu}{m!\,d}\sum_{g\in S_m}
      \overline{\chi^\nu(g)}\,\operatorname{Tr}(S(g))
             \big(\overline{S(g)}\otimes Z(g)\big).
$$
The lifts use matching words, so their phases cancel. This
operator belongs to the algebra of the action on $Y\otimes[R]$,
and it commutes with that action by invariance of partial trace
under conjugation on $B$. It is therefore central. By the
[homogeneous rectangle identity](mixed-spin.md#1-the-two-maps)
$Y\otimes[R]\simeq V_\beta$, with
$\beta=(q+p-1,q+p-3,\ldots,q-p+1)$ of length $p$. The difference
$m-\ell(\beta)=p(q-1)$ is even, including when $q-p>0$. Hence
there is exactly one spin irrep here, with multiplicity $2^{p/2}$.
The central operator is scalar. In particular *every* ordinary
isotype has probability equal to its rank fraction, independent of
the state of $Y\otimes[R]$, including entanglement with a reference.

For $\nu=R$ the [rectangle multiplicity count](rectangle-spin.md#3-the-parity-term-on-the-copy-space)
gives $2^p$ copies after suppressing $L$, also for the
[square](square-spin.md#3-a-collective-hamiltonian-on-an-unknown-copy-space).
The rank fraction is $2^p f^R/(d^2 f^R)=2^{p-m}$. Thus a circuit
tailored only to the odd-frequency isotype has no automatic
guarantee on almost all of the second input's norm.
