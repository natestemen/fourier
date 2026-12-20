# How often can a circuit materialize the compact carry?

The [compact shifted readout](shifted-readout.md) uses $p^2$
fermionic occupation bits for a rectangle $R=(q^p)$ of even area
$m=pq$, $q\ge p$. There is a cost to exposing these bits repeatedly.
Even arbitrary gates **between** the checkpoints below cannot remove
that cost by accelerating the arithmetic.

Assume bounded gate arity and a fixed circuit with public checkpoints
after groups of at most $B$ letters, $1\le B=o(m)$. At a checkpoint
require the ideal prefix conversion, including the unchanged ordinary
suffix stored as a row word, to clean vector error at most $1/1024$
uniformly over inputs and references. The prefix state includes the
shifted path, the legal carry in the coordinates of
[§§2–3](shifted-readout.md#2-the-compact-carry-and-its-legal-projector)
and the external spin. Each occupation bit has a dedicated output
wire. Public relabeling of wires between checkpoints is allowed.
Charge operations that depend on the data. There is no provision
for uncharged indexed access. Then for growing $p$ the gate count is
$$
                \boxed{\displaystyle \Omega(mp^2/B).}          \tag{1}
$$
In particular the literal one-letter stream costs at least quadratic
gates on a square. A quasilinear implementation using these coordinates
at regular checkpoints would have to group
$\widetilde\Omega(p^2)$ letters. The bound is uniform in $q$, even
when the width is much larger than the height.

A second bound in §5 concerns a different interface, a separately
materialized **ordinary prefix shape** in any pure orthogonal code.
It applies without requiring the fermionic representation.
Both bounds leave open a circuit for the same terminal unitary that
avoids the indicated checkpoints.

## 1. A row birth writes a whole column of possible addresses

Use the notation of the [compact carry](shifted-readout.md).
Let $\nu$ be a strict shape with $v\ge2$ positive rows and
$\nu_v=1$, of size $n$. Write $\sigma=\nu-e_v$ and suppose this
is a legal shifted predecessor. On a path $T$ to $\sigma$ write
$$
      V_{Tv}=\sum_a w_a\otimes |a\rangle,\qquad
      w_v=c_v V_T,\qquad
      c_v^2=\prod_{i<v}\frac{\sigma_i-1}{\sigma_i+1}.
$$
The newly born row has identity rotor. Here $|a\rangle$ is the
last letter and $w_a$ acts on the spin $D$. The
[highest equations](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge)
give $E_{uv}w_u=-w_v$ and $E_{uv}w_v=0$ for all $u<v$, with
generators on the old sites. For a unit spin $z$,
$$
 \|E_{vu} w_v z\|^2=\nu_u c_v^2,\qquad
 c_v^2=|\langle E_{vu}w_v z,w_u z\rangle|.
$$
The first identity uses $[E_{uv},E_{vu}]=E_{uu}-E_{vv}$ and
the old weight $\sigma$. In particular
$$
                  \|w_u z\|^2\ \ge\ c_v^2/\nu_u .              \tag{2}
$$

Consider the legal encoding of the joint highest vector $V_{Tv}z$
when both the ordinary and shifted weights are $\nu$.
Put $\Pi=\Pi_\nu^q$, $g=g^\nu$, $d=2^{v-1}$. Its form is
$$
   d^{-1/2}\sum_{I\ {\rm even}} X_I\otimes C_I^\dagger z,
   \qquad X_I=\Pi\Gamma_I/\sqrt g .                            \tag{3}
$$
Indeed the $X_I$ are orthonormal by the Cartan action on each
highest frame and the normalized spin trace. Every summand
evaluates using [equation (4) of the carry](shifted-readout.md#2-the-compact-carry-and-its-legal-projector)
to the same highest vector with coefficient $1/d$ including the
outer factor. Thus the unit vector (3) is the unique legal lift
by the partial-isometry identity there. This uses no assumption
that $\nu$ itself is a rectangular endpoint.

Take the spin maximally entangled with a reference. The external
factors in (3) are then orthogonal, so occupation statistics are
the uniform mixture over $I$. Let $f_{uv}$ be the occupation bit
of the fermionic pair with left color $u$ and right color $v$.
We claim the exact formula
$$
 \Pr(f_{uv}=1)
    =\frac{1}{2g^\sigma \dim D}
       \sum_{T:\,\operatorname{shape}(T)=\sigma}
                    \|w_u(T)\|_{\rm F}^2
    \ \ge\ \frac{c_v^2}{2\nu_u}.                               \tag{4}
$$
Here the norm is Frobenius and $w_u(T)$ comes from the extension
$Tv$. Only the lower bound for $u<v$ uses (2).

To prove (4) expand a compact operator as paired words with a spin
blade. The right word has exactly one $v$. On any fixed right word,
right multiplication by $\Gamma_v$ toggles the blade bit there.
Right multiplication by $\Gamma_a$ for $a<v$ is unitary and
preserves this bit, since it involves only sites of right color
$a$. Pairing even subsets by symmetric difference with $\{a,v\}$
therefore gives probability $1/2$ of occupancy conditional on
the color words. A possible Clifford sign has no effect here.
The word probabilities themselves are independent of $I$ by the
same right unitarity. Bosonic GT compression preserves the
occupation measurement. Since the paired word is signed symmetric,
the probability of the pair $(u,v)$ at any given site equals that
at the last site.

Write $P_a$ for projection onto last letter $a$. The last-site pair
probability is $\|P_u\Pi P_v\|_{\rm F}^2/(g\dim D)$. In fact
$$
         \Pi P_v\Pi = c_v^2\sum_{T:\,\operatorname{shape}(T)=\sigma}
                                    V_{Tv} V_{Tv}^\dagger .
$$
The last-letter evaluation at $v$ vanishes on paths ending in
an earlier row by the highest equations. The surviving evaluations
are orthogonal across the old paths. Taking the trace against
$P_u$, multiplying by $n/2$, and using
$n g^\sigma c_v^2/g^\nu=1$ from the
[shifted hook ratio](shifted-readout.md#removing-the-apparently-small-amplitude)
proves (4). In particular the events $f_{uv}=1$ for fixed $v$
and different $u$ are **disjoint** in this state.

## 2. Reaching these states from the actual input

Fix an old path $T$ ending at $\sigma$. Suppose both
$\sigma+e_1+e_v\subseteq R$ and the two possible orders
of these additions are legal. Use the joint highest $V_T z$
with the reference of §1 as an ordinary prefix. It belongs
to the ordinary highest space of weight $\sigma$, so it can
be written as an ordinary tableau superposition with the spin
by the [ordinary frame convention](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates).
Every term extends to $R$ by appending the same two row letters
and any fixed legal common suffix. This gives two genuine
rectangular inputs, identical through position $n-1$, differing
only by the order of letters $1,v$ at $n,n+1$.

* Appending $1$ first is already joint highest, with shifted
  shape $\sigma+e_1$. The compact right weight has no $v$, so
  every $f_{uv}$ is zero.
* Appending $v$ first uses the normalized ordinary highest
  projection with scalar $b_v$ from
  [equation (3)](shifted-readout.md#1-a-leading-coefficient-with-an-inverse-polynomial-bound).
  Its component on path $Tv$ is $(c_v/b_v)V_{Tv}z$.
  Indeed $V_{Tv}$ is ordinary highest of weight $\nu$ and
  evaluating its last letter gives $c_v V_T$. In this path
  the entire weight-$\nu$ space is highest by the lowering
  description. Thus the branch probability is
  $c_v^2/b_v^2\ge c_v^2$. The normalized branch has exactly
  the statistics of (4). Other paths are orthogonal in the
  saved shifted word.

For any set $S$ of rows $u<v$, the probability that some
$f_{uv}$ with $u\in S$ is one in the second output at letter $n$
is therefore at least
$$
                        \sum_{u\in S}\frac{c_v^4}{2\nu_u}.     \tag{5}
$$

## 3. Many rows at each of many sizes

Put $P=8\lfloor p/8\rfloor\ge128$, $L=P/4$, $b=P/8$.
Use **every** integer
$$
       9Pq/40\ \le\ k=n-1\ \le\ 23Pq/100 .
$$
For each integer $t$ from $P/8$ to $P/4$, set $v=L+t+1$.
Take the last $t$ positive rows of $\sigma$ to be
$b+t-1,\ldots,b$. Their total size is $H=tb+\binom t2$.
Write $k-H-\binom L2=La+r$ with $0\le r<L$.
Take the top $L$ lengths to be $a+L-i+\mathbf 1_{i\le r}$
for $1\le i\le L$. They are strictly decreasing. Since
$3P^2/128-P/16\le H\le P^2/16$,
$$
   a\ge 9q/10-3P/8-1>q/2,\qquad
   a+L\le 23q/25+P/32+3/4<q-1.
$$
The short rows have length below $3P/8$. Hence the two extensions
in §2 exist. Also $\ell=v-1\le P/2$, so strictness gives
$$
     c_v^2\ge
       \prod_{i=0}^{\ell-1}\frac{b+i-1}{b+i+1}
       =\frac{(b-1)b}{(b+\ell-1)(b+\ell)}\ge 1/32 .
$$
In particular (5) on any $S$ among the $t$ short rows is at
least $|S|/(2048P)$. Keeping these rows short is what makes
the error tolerance independent of $q/p$.

## 4. Charging wires across a batch

Consider a batch ending at any of the letter positions $n$
in §3. If the cumulative clean error at each boundary is
$\epsilon$, applying the actual batch to an ideal input at
the preceding boundary incurs error at most $\eta=2\epsilon$
by unitarity. The two ideal inputs of §2 at that boundary
are identical except for the two unconsumed letter registers
at $n,n+1$. This also holds if the batch begins far earlier
than $n-1$, since ideal prefix processing leaves those letters
alone.

At the output ignore the $O(\log p)$ wires that could have
come directly from those two registers by public relabeling.
For a given $v$ let $S$ consist of short rows whose $f_{uv}$
output wires are neither ignored nor acted upon by a gate
in this batch. The joint marginal on these untouched wires
must be identical for the two inputs. On the input appending
$1$ first, the norm projected onto any of these bits being
one is at most $\eta$. On the input appending $v$ first, the
ideal projected norm is therefore at most $2\eta$. By §3,
$$
            |S|\le 8192 P\,\eta^2\le P/32 .
$$
Since $t\ge P/8$, at least $3P/32$ wires per column must be
touched or ignored. The circuit is fixed over all these
choices of $v$. The columns are disjoint and the ignored
wires are common to them all. Thus one batch costs
$\Omega(p^2)$ gates. The interval in §3 contains $\Theta(m)$
successive letters and hence $\Omega(m/B)$ batch ends.
This proves (1). The argument concerns gates, independent
of how many bits can be operated on in parallel.

## 5. A separate bound for any pure prefix-shape code

Suppose instead that at each checkpoint a fixed register
contains a pure orthogonal code $|C_{k,\lambda}\rangle$ of the
current ordinary shape $\lambda$ for every input with that
definite prefix shape. Codes may change with the time $k$.
There is no restriction on the remaining representation or
its dependence on the path. The designated register occupies
the same wires at both ends of each batch. With uniform clean
boundary error $\epsilon\le1/1024$ the gate bound is
$$
    \Omega\!\left(\frac{m}{B}\,p\,
       \log\!\left(1+\min\{q/p,1/\epsilon\}\right)\right).       \tag{6}
$$
Use $1/\epsilon=\infty$ in the exact case.

To see this, put $P,L$ as above and
$a=\min\{\lfloor q/P\rfloor,\lfloor 1/(64\epsilon)\rfloor\}$.
For every batch starting at
$0.45 Pq\le k\le0.46 Pq$ use $L$ independent labels
$x_i\in\{0,\ldots,a\}$. In the bottom $P/2$ of the first
$P$ rows put the pairs
$$
 \big(2a(L-i)+a+x_i,\ \ 2a(L-i)+a-x_i\big),\quad 1\le i\le L .
$$
Their size is $2aL^2\le Pq/8$, with maximum width at most $q/2$.
Fill the first $P/2$ rows as equally as possible to reach
size $k$, in decreasing order. Their lengths range between
$0.65q-1$ and $0.92q+1$, so these are valid shapes inside $R$.
Every pair of labels differing by one unit in one coordinate
has a common child, their componentwise maximum. This child
can be extended to the end of the batch and to $R$. Thus some
two valid inputs with these different starting codes have
the same ending code.

Let $A$ be the untouched part of the code register, $Z$ its
touched part of $z$ qubits. For adjacent labels the code states
admit purifications of their $A$ marginals within $4\epsilon$
in vector norm. Indeed the batch does not act on $A$. Its two
outputs on the ideal starting states are each within
$2\epsilon$ of their ideal ending states. A unitary outside
the entire code register aligns the latter states exactly,
since their ending pure codes agree. All other registers,
including any reference, can be included in the purifications.
Equivalently, by composing the two batch maps and the alignment,
one can take one starting code with blank auxiliary registers
within $4\epsilon$ of its neighbor by a unitary off $A$.
The auxiliary states at the start can be prepared and removed
off $A$ since each starting code is pure.

Take all labels independent uniform. Conditional on all other
labels, the $a+1$ possible $A$ states for one coordinate have
purifications within $4a\epsilon$ of one common unit vector by
composing the consecutive alignments. Their uniform mixture
of purifications has rank at most $a+1$ and an eigenvalue at
least $1-\delta$, $\delta=(4a\epsilon)^2\le1/256$.
By data processing the mutual information of this coordinate
with $A$ is therefore at most
$h_2(\delta)+\delta\log_2 a\le\frac12\log_2(a+1)$, where
$h_2$ is binary entropy. By the chain rule, giving all other
labels as side information at each term and using independence,
$$
 I(x;A)\le\tfrac12 L\log_2(a+1),\qquad
 I(x;AZ)=L\log_2(a+1).
$$
The second equality uses orthogonality. Adding $z$ qubits can
increase mutual information by at most $2z$, by subadditivity
and the triangle inequality for entropy. Therefore
$z\ge L\log_2(a+1)/4$. Counting the batch starts proves (6).

## 6. Scope and checks

For a square, (6) already forces batches of
$\widetilde\Omega(\sqrt m)$ letters for quasilinear cost with
a separate shape code. The occupation bound (1) is stronger
on its own interface. It does not require a separate shape
register. A circuit can try storing a shape implicitly in
the path, rotating the fermionic coordinates into an entirely
different internal basis, or computing a large block change
directly without exposing its intermediate compact states.
Small final error alone does not imply small errors at the
checkpoints. These arguments give no unrestricted QFT
lower bound.

The [checks](../../../tests/test_stream_bound.py) evaluate the
occupation probabilities from explicit highest frames and
individual Clifford components, and verify the shape families
used in the two counting arguments.
