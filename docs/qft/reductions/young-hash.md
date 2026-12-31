# Compressing a tuple of permutation labels by sparse parities

Write $[L]=\{0,\ldots,L-1\}$ and use binary logarithms. A label
string for a permutation of $[L]$ is its list of values in order,
using $w$ bits per value when $L=2^w$. Inverse permutations have
the same set of label strings.

**Lemma.** Let $w\ge 1024$ be a power of two, $L=2^w$ and $b\ge 1$
an integer. Let $\mathcal X$ be the set of concatenated label strings
of $b$ permutations. Put
$$
      v=bwL,\qquad H=b\log(L!),\qquad
      q=\lfloor H-bL/w^2\rfloor,\qquad k=\lceil20\log w\rceil .
$$
There is a binary linear map $A:\{0,1\}^v\to\{0,1\}^q$ with at most
$k$ nonzero entries per row such that
$$
                    |A(\mathcal X)|\ \ge\ 2^{q-1}.
$$
The map uses at most $q(k-1)$ binary XOR gates with fixed wiring
and free fan-out. All bounds are uniform in $b$.

Choose one representative of each occupied output. For a uniform
$X\in\mathcal X$, the probability that $X$ is the chosen
representative of its output is at least $2^{q-1-H}$. Each occupied
output together with this event has probability exactly $2^{-H}$.
These statements use only the size of the image. We make no
efficiency claim for finding the representative.

## 1. A collision estimate suffices

Choose each row of $A$ independently by drawing $k$ input positions
uniformly with replacement and taking their parity. Repeated
positions cancel in pairs. For independent uniform $X,Y$ in
$\mathcal X$, let $\Delta$ be their Hamming distance and put
$$
           \alpha=\Delta/v,\qquad U=|1-2\alpha| .
$$
For a fixed pair, the expected sign of the parity of the sampled
differences is $(1-2\alpha)^k$. Consequently
$$
 \Pr_A[AX=AY\mid X,Y]
    =\left(\frac{1+(1-2\alpha)^k}{2}\right)^q
    \le 2^{-q}(1+U^k)^q .
$$
We show that the full collision probability is at most $2\cdot2^{-q}$.
Then some fixed map satisfies this bound. If $p_z=\Pr_X[AX=z]$
for that map, its collision probability is $\sum_z p_z^2$.
Cauchy–Schwarz gives $1\le |A(\mathcal X)|\sum_z p_z^2$,
proving the lemma.

We use
$$
        \frac{9v}{10}\le q\le v,\qquad H-q\ge v/w^3 .
$$
Indeed, integrating $\ln x$ from $1$ to $L$ bounds $\ln(L!)$
below by $L\ln L-L+1$. Thus $q\ge v-bL\log e-v/w^3-1$.

## 2. Distances near half the length

Fix $X$ and expose the values of $Y$ one at a time in list order.
Initially $\mathbb E[\Delta\mid X]=v/2$ since every bit of each
uniform permutation value is unbiased. At any step, completions
for two different choices of the next value correspond bijectively
by swapping those two values in the current list. This changes
at most $2w$ bits. The possible conditional expectations of
$\Delta$ after this step thus span an interval of length at most
$2w$. Each increment of the conditional expectation has conditional
mean zero and absolute value at most $2w$.

For such an increment $Z$, convexity bounds $e^{\lambda Z}$ by the
chord joining its values at $\pm 2w$. Taking conditional expectation
gives at most $\cosh(2w\lambda)\le e^{2w^2\lambda^2}$, where the last
inequality follows by comparing power series. Iterating over the
$bL$ increments gives
$$
     \mathbb E[e^{\lambda(\Delta-v/2)}\mid X]
        \le e^{2bLw^2\lambda^2}.
$$
For $t>0$, apply Markov's inequality with
$\lambda=\pm t/(4bLw^2)$ to the two tails. Substituting $t=uv/2$
and averaging over $X$ gives
$$
                     \Pr[U\ge u]\le 2e^{-bL u^2/32}.
$$

On $U\le 1/2$, we have
$qU^k\le v2^{2-k}U^2\le bL U^2/128$.
For $T=bL U^2/128$ the preceding tail bound gives
$$
 \mathbb E[(1+U^k)^q\,\mathbf 1_{\{U\le 1/2\}}]
    \le\mathbb E e^T
    =1+\int_0^\infty e^t\Pr[T>t]\,dt
    \le1+\int_0^\infty 2e^{-3t}\,dt=\frac53 .
$$
These distances therefore contribute at most $(5/3)2^{-q}$
to the collision probability.

## 3. The two distance tails

Write $\beta=\min(\alpha,1-\alpha)$ and let $h(x)$ denote binary
entropy, with $h(0)=h(1)=0$. For fixed $X$, at most
$2\binom v{\beta v}\le 2^{1+v h(\beta)}$ strings $Y$ have this
value of $\beta$. This counts even strings outside $\mathcal X$.
The binomial bound follows by keeping just the term at $\beta v$
in the expansion of $(\beta+(1-\beta))^v$.

For $0\le\beta\le 1/4$ put
$$
       a(\beta)=-\log\left(\frac{1+(1-2\beta)^k}{2}\right).
$$
We claim
$$
              v h(\beta)-q a(\beta)\le v/(2w^3).
$$
Here are four ranges. We use monotonicity of $h$ up to $1/2$ and
$h(x)\le x\log(e/x)$ for $x>0$, obtained from
$-(1-x)\ln(1-x)\le x$.

* For $\beta\le w^{-5}$, entropy alone gives
  $h(\beta)\le w^{-5}(5\log w+\log e)\le 1/(2w^3)$.
* For $w^{-5}\le\beta\le 1/(2k)$, we have
  $(1-2\beta)^k\le e^{-2k\beta}\le 1-k\beta$.
  The last bound uses $e^{-x}\le 1-x/2$ on $[0,1]$.
  Hence $a(\beta)\ge k\beta/(2\ln 2)$ and
  $q a(\beta)\ge v\beta(5\log w+\log e)\ge v h(\beta)$.
* For $1/(2k)\le\beta\le 1/64$,
  $a(\beta)\ge -\log((1+e^{-1})/2)>1/2$ and
  $h(\beta)\le h(1/64)<1/8$.
* For $1/64\le\beta\le1/4$, we have
  $(1-2\beta)^k\le e^{-k/32}<1/32$ since $k\ge200$.
  Thus $a(\beta)>19/20$ while
  $h(\beta)\le h(1/4)<5/6<(9/10)(19/20)$.

Each $Y$ has conditional probability $2^{-H}$ given $X$. For a
fixed $\beta$ the probability of collision conditioned on $X,Y$
is at most $2^{-q a(\beta)}$. Summing over at most $v+1$ possible
values of $\beta$ on $U>1/2$ gives a contribution at most
$$
   2(v+1)2^{-H+v/(2w^3)}
       \le 2^{-q}\,2(v+1)2^{-v/(2w^3)}
       \le \tfrac13\,2^{-q}.
$$
For the last inequality,
$\log(6(v+1))\le\sqrt v\le v/(2w^3)$ since $v\ge w2^w$ and
$w\ge1024$. Combining this with §2 gives the required collision
bound.
