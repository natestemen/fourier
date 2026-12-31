# An all-sizes lower bound for the constant-error Young transform

**Theorem.** Let $G_\epsilon(n)$ be the minimum two-qubit gate count for the full
[Young orthogonal transform](../hexagon/main.tex) on $S_n$, with
binary one-line inputs and two separately stored tableau indices.
Use the manuscript's box coordinates or two tableau row words.
Allow arbitrary depth, connectivity, arbitrary one- and two-qubit
unitaries, free one-qubit gates and any number of clean ancillas.
Assume operator norm error at most $\epsilon$ on the legal input
isometry, with all workspace included and ideally returned to zero.

There is an absolute $c>0$ such that for each fixed
$0\le\epsilon<\sqrt{2-\sqrt2}$, in particular for
$\epsilon\le1/4$, and **every sufficiently large** $n$,
$$
        G_\epsilon(n)=\Omega\!\left(n\log n\,(\log\log n)^c\right).
$$
Thus $G_\epsilon(n)=\omega(n\log n)$ in this model. The proof also
covers the manuscript's **channel guarantee with discarded workspace**
(§2) and root-mean-square error at most $1/4$ over uniform
permutation inputs (§7). This research proof has not been formalized in Lean.
Logarithms are base two.

The proof uses a fixed permutation of the wires between two
inversions to apply a fixed bijection independently to each word.
We pack many small lists into one word and put the required decoding
in that fixed bijection. Random permutation labels leave a gap of
order $2^w$ bits per list between entropy and raw binary length. The
[compression lemma](young-hash.md) accounts for that loss. The
direct argument uses the quantum permutation predictor lower bound.
Section 6 gives the corresponding reduction to the signed lookup
problem, including its order of quantifiers.

## 1. External input

Use Definitions 7.2–7.3 and Theorem 7.4 of Claude,
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf).
See also the [formal statements of NoPredictor and GuessingIsHard](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Statements.lean).
We only use the printed exponent three.

Write $[L]=\{0,\ldots,L-1\}$. For powers of two $t,w$, put $L=2^w$.
Take $t$ independent uniform permutations $\pi$ on $[L]$. They act
on arrays within lists by $(\pi Y)_{\pi(i)}=Y_i$. Let $Y,Z$ be
independent uniform arrays of $tL$ words of $w$ bits, independent of
the permutations. Choose fixed labels $(i,0)$ of $2w$ bits. The
predictor receives the permuted labels, so at position $j$ it gets
$\pi^{-1}(j)$, as well as both arrays. Its output is a bit $e$.

There is $\eta>0$ such that for every sufficiently large integer $p$
there are powers of two $p^\eta\le d\le w\le p$ for which **every**
power-of-two list count $t$ and every quantum predictor of size at
most $d^3tLw$ satisfy
$$
   \mathbb E_\pi\left|\mathbb E_{Y,Z,\mathrm{circuit}}
             (-1)^{e+\langle\pi Y,Z\rangle}\right|
          < 2^{-tL/d}.
$$
The binary inner product runs over all the bits. Fixed wiring is
allowed, with no uniformity requirement. The size counts the gates
for classical processing too.

## 2. A fixed bijection on every value

Set $r=\lfloor\log n\rfloor$ and $m=2^r$. Pad permutations $g$ of
$[m]$ by fixed points up to $n$ and shift to one-based values when
feeding the circuit. Adding or subtracting one costs $O(\log n)$
gates per slot. Give malformed outcomes a fixed total decoding,
for example by subtracting one and truncating to $r$ bits.

Write $U$ for the circuit, $F$ for the ideal isometry and $S$ for
the tableau swap. Real orthogonality gives
$SF|g\rangle=F|g^{-1}\rangle$. Both $SU|g\rangle$ and
$U|g^{-1}\rangle$ have real overlap at least $a=1-\epsilon^2/2$
with that ideal vector. Decomposing along it in the underlying
real inner product gives mutual real overlap at least
$2a^2-1>0$. Therefore $U^\dagger S U$ followed by measurement
returns the correct inverse with probability at least
$$
                      \beta=(2a^2-1)^2>0 .
$$

**Discarded workspace.** Alternatively, allow the unitary $U$ to
leave arbitrary garbage in the work registers. Suppose its output
channel after discarding those registers differs from the ideal by
diamond norm at most a fixed $\delta<1$ on the legal subspace.
We can use $\beta=(1-\delta)^2$ here and throughout. In fact it
suffices to have trace norm error at most $\delta$ on the following
pure input states, using the full norm without a factor of $1/2$.

For $h=g^{-1}\ne g$, use the two inputs
$|\psi_\pm\rangle=(|g\rangle\pm|h\rangle)/\sqrt2$.
Their ideal outputs are eigenvectors of the tableau swap of
eigenvalues $+1,-1$, respectively. Since $\|S\|=1$, the actual
expectations of the swap differ from those values by at most
$\delta$. Extend $S$ by the identity on all work registers.
Subtracting the two expectations before discarding gives
$$
  2\operatorname{Re}\langle Uh|S|Ug\rangle
   =\langle U\psi_+|S|U\psi_+\rangle
    -\langle U\psi_-|S|U\psi_-\rangle\ge 2(1-\delta),
$$
where $|Ug\rangle$ denotes $U$ applied to $|g\rangle$ with clean
initial workspace. If $h=g$, use $|g\rangle$ itself, whose ideal
swap expectation is one. In both cases the measured inversion
succeeds with probability at least $(1-\delta)^2$. The predictor
runs the gates of $U$ and their adjoints, retaining the workspace
until after $U^\dagger$. It needs no inverse of a noisy channel.

**Applying the bijection.**
Let $Q$ be **any fixed bijection** of the $r$-bit strings. Given a
list of all $m$ different words, regard the word in slot $i$ as
$g(i)$. Invert, put the old slot $Q^{-1}(j)$ into new slot $j$,
and invert again. On two correct answers the result is
$$
               (g^{-1}\circ Q^{-1})^{-1}=Q\circ g.
$$
The second input is legal whenever the first answer is correct.
Use fresh workspace, so the joint success probability is at least
$\beta^2$. The bijection $Q$ is used only to choose which wires go
where. Even if implemented by SWAP gates, a fixed permutation of
$mr$ bits costs at most $mr$ swaps. This does not implement an
arbitrary permutation supplied at run time for free.

The two inversions and conversions have predictor size
$O(G_\epsilon(n)+n\log n)$ when using a minimizing circuit.
Merge one-qubit gates on each wire between consecutive two-qubit
gates. Isolated wires outside the data and swapped registers do
not affect the observed output and may be dropped. The number of
remaining one-qubit segments is $O(G_\epsilon(n)+n\log n)$.
Measurements and coins can be deferred by retaining the old
registers, copying basis bits by CNOT, preparing fair bits by
Hadamards and using reversible Boolean gates with fresh workspace.
This costs constant overhead, since a Toffoli uses a constant
number of two-qubit gates.

## 3. Packing the predictor input into slots

We give the construction for any sufficiently large power of two
$w$ with $2wL\le r$, $L=2^w$. Let $b$ be the largest power of two
with $2bwL\le r$ and put
$$
     v=bwL,\qquad r/4<v\le r/2,\qquad
     M=m/4,\qquad t=Mb .
$$
All these counts are integers and $t$ is a power of two.
Partition the $t$ lists into $M$ groups of $b$ lists. In one group
write $X$ for the $v$ bits of the $b$ inverse permutations given
by the permuted labels, and $z$ for the $v$ bits from $Z$. The $X$
are independent uniform on a set $\mathcal X$ of size $2^H$, where
$H=b\log(L!)$. The $z$ are independent uniform bit strings.

By the [sparse parity lemma](young-hash.md), for
$q=\lfloor H-bL/w^2\rfloor$ there is a fixed binary matrix $A$
with $q$ rows of weight $O(\log w)$ for which at least $2^{q-1}$
outputs occur on $\mathcal X$. For each occupied output $h$
fix one representative $X_h$ from its preimage. Interpret $X_h$
as a tuple of inverse permutations. For unused $h$ take the tuple
of identities. Let $T_h$ be the permutation of the $v$ payload bits
that moves the word at $j$ to the slot specified by $X_h(j)$
within each list.

For each of the $M$ active slots take as its value the $r$-bit word
$$
                        (AX,z,u)
$$
where $u$ consists of $r-q-v\ge0$ independent fair bits. In the
remaining $m-M$ slots put independent uniform $r$-bit words.
Define the static bijection on the $m$ possible word values by
$$
                 Q(h,z,u)=(h,T_h z,u).
$$
It is a bijection because each $T_h$ is one. The circuit **never
computes** $h\mapsto X_h$ on a runtime input. For each fixed
position $(h,z,u)$, the position $(h,T_hz,u)$ is determined when
wiring the circuit in §2. The input-dependent work is computing
$AX$ and forming the array, at cost $O(Mv\log w+mr)$ gates.

## 4. Legality and success probability

Call an active slot good if $X=X_{AX}$. For each word $(h,z,u)$
with occupied $h$, the probability of seeing that word **and**
having a good slot is exactly
$$
                  2^{-H} 2^{-v} 2^{-(r-q-v)}
                    =2^{q-H}/m .
$$
There are at least $m/2$ such words. Expose the $M$ active slots
in order, requiring each to be good and to avoid all earlier
values. At each step at least $m/4$ choices remain, so each
conditional success probability is at least $2^{q-H-2}$.
Given these distinct words the uniform remaining slots complete
the permutation with probability
$$
   \frac{(m-M)!}{m^{m-M}}\ \ge\ \frac{m!}{m^m}\ \ge\ e^{-m}.
$$
The first inequality follows by restoring the omitted factors
$j/m\le1$ and $e$ here is the base of natural logarithms.

Apply §2 and read the payloads in the active output slots, calling
the result $\widehat Z$. In a good slot $T_h z$ is exactly the
corresponding part of $\pi^{-1}Z$. On malformed inputs or inversion
errors we merely require a total procedure producing the same number
of bits. Thus
$$
    \Pr[\widehat Z=\pi^{-1}Z]\ \ge\
         \beta^2\,2^{-M(H-q+2)} e^{-m}.
$$
Nothing so far uses $Y$. Now output $e=\langle Y,\widehat Z\rangle$.
For each fixed $\pi,Z$ and realization of all the randomness and
measurements in the construction,
$$
  \mathbb E_Y (-1)^{e+\langle\pi Y,Z\rangle}
   =[\widehat Z=\pi^{-1}Z].
$$
This is orthogonality of binary characters. In particular the
conditional correlation is nonnegative, so the probability bound
is a bound on the mean correlation too. No promise on the behavior
on illegal inputs is needed.

For every $1\le d\le w$, the negative binary logarithm of our
probability bound, divided by $tL/d=MbL/d$, is at most
$$
 \frac{d}{w^2}
 + \frac{d}{bL}\left(3+4\log_2(\mathrm e)
                         +\frac{\log_2(1/\beta^2)}{M}\right)
 =o(1)
$$
as $w\to\infty$, uniformly in $b$ for fixed $\epsilon$.
We used $H-q<bL/w^2+1$ and $m=4M$. Hence the predictor exceeds
the threshold $2^{-tL/d}$ for all sufficiently large $w$.

## 5. The bound at every size

For any sufficiently large $n$ put $p=\lfloor(\log r)/2\rfloor$.
Use $d,w$ supplied by §1 at **this** $p$. Then $w\ge p^\eta$
tends to infinity and $2w2^w\le2p\sqrt r\le r$. Thus §3 works
for whichever width the external theorem supplies. Also
$$
                  tLw=Mv>mr/16=\Omega(n\log n).
$$

Including the final inner product, the size is at most
$C(G_\epsilon(n)+mr\log w)$ for an absolute $C$. Theorem 7.4 and
§4 force
$$
              C(G_\epsilon(n)+mr\log w)>d^3tLw>d^3mr/16 .
$$
Since $\log w\le\log p=o(p^{3\eta})$ and $d\ge p^\eta$, we obtain
$$
           G_\epsilon(n)=\Omega(n\log n\,(\log\log n)^{3\eta}).
$$
Crucially, $b$ grows as $w$ shrinks. Thus the number of payload bits
stays proportional to $n\log n$. The
[earlier interval argument](young-predictor.md) gives a larger
power of the logarithm on some intervals, but needs one full
physical slot per word for the second inversion.

**Size of the parameters.** The [sparse parity lemma](young-hash.md)
as stated assumes $w\ge1024$. Since $w\le p=\lfloor(\log_2 r)/2\rfloor$
and $r=\lfloor\log_2 n\rfloor$, this choice alone requires
$n\ge 2^{2^{2048}}$. This is a constraint of the proof as written.
The predictor theorem and the final comparison of costs impose
additional asymptotic conditions, so the proof gives no explicit
sufficient threshold.

## 6. The lookup consequence

We spell out how the same construction provides the missing
[lookup implication](young-translate.md#5-consequence-for-a-hypothetical-cheap-subsequence).
Here we use Lemmas 19.3 and 20.2 of the
[paper in §1](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf).
The following quantitative form uses just **one** circuit size $n$.
It gives a second derivation of the bound directly through lookups.

Fix the constants
$a,k_1$ from §19.2 of the paper, and a constant number $J$ of
levels. For a large integer $\ell$ let $B=2^\ell$ and set
$$
       d=B^a/2,\quad w_j=B^{a+j},\qquad
       b_0=B^a,\quad b_{j+1}=B(b_j-2).
$$
Here $b_j$ are the paper's cell widths, unrelated to the packing
count $b$ of §3.

**Lookup implication.** For an absolute constant $\gamma>0$ and
$\ell$ sufficiently large in terms of $J$ and $\epsilon$, suppose
$$
  2w_{J-1}2^{w_{J-1}}\le r,\qquad
  G_\epsilon(n)\le \gamma B^{3a}n\log n .
$$
Then **every** address width $b_{J-1}\le P<b_J$ has lookup
overhead at most $B^{k_1}$. There is no upper restriction on $n$.

Indeed, for each $w=w_j$ with $j<J$, §§2–4 give a quantum
predictor at some power-of-two list count $t$ with correlation at
least $2^{-tL/d}$. Its size divided by $tLw$ is at most
$$
  16 C\left(\frac{G_\epsilon(n)}{mr}+\log w\right)
  \le 16 C\left(4\gamma B^{3a}+(a+J-1)\ell\right)
  \le d^3
$$
by $n\log n\le4mr$, choosing $\gamma$ small enough and then
$\ell$ large enough. The conversion in the
proof of Theorem 20.1 gives the signed predictors required by
Lemma 19.3. Apply Lemma 20.2 to the signed input distribution
obtained by weighting each draw by the target sign. Our correlation
is already nonnegative for each permutation by §4. With
$s=d^3tLw$, choose $u$ the least power of two at least $c_6d^4w$,
where $c_6$ is the lemma's constant. The bounded signed sum on $u$
independent copies has mean correlation at least
$$
             2^{-c_6s}\,2^{-utL/d}\ \ge\ 2^{-2utL/d}.
$$
Taking the absolute value after conditioning on permutations can
only increase this lower bound. Its size is at most
$c_6 s u\log u\le d^4utLw$ since $\log u=O_J(\ell)=o(d)$.
The $ut$ lists still have product distribution, and the keys
are fixed address labels in each copy. Thus the paper's
condition (Predictor) holds with one digit for all $j<J$.

For any $P$ in the stated interval, Lemma 19.3 now gives
lookup overhead at most $B^{k_1}$.
In detail, some $m'\ge P$ works for every integer $\theta\ge1$.
A signed sum of size at most $\theta B^{k_1}P2^{m'}$ approximates
$$
       \prod_{i=1}^{2^{m'}} f(a_i)
$$
pointwise within $2^{-\theta P2^{m'}}$, with the common table
$f:\{0,1\}^P\to\{0,1,-1\}$ **supplied as input** along with the
addresses. See [the signed-sum definitions](young-batch.md#1-external-theorem).
The variable table in this conclusion is distinct from the fixed
bijection $Q$ in §2.

**Applying the obstruction.** Take $J>k_1/\delta$ for the constant
$\delta$ of Theorem 7.8. The key point is that $k_1$ is independent
of $J$. For large $\ell$ the least multiple $P$ of 129 at least
$b_{J-1}$ satisfies $B^J\le P<b_J$, since
$b_j=B^{a+j}-2\sum_{i=1}^{j}B^i$ and $a>1$.
Lemma 19.3 also supplies translations at the same overhead.
Thus $B^{k_1}<P^\delta$ contradicts Theorem 7.8.

For each sufficiently large $n$, put $p=\lfloor(\log r)/2\rfloor$
as in §5 and $\ell=\lfloor(\log p)/(a+J-1)\rfloor$. Then
$w_{J-1}\le p$ ensures the first hypothesis of the lookup
implication. The second must fail. Since
$B\ge p^{1/(a+J-1)}/2$, this proves
$$
 G_\epsilon(n)=\Omega\!\left(n\log n\,(\log\log n)^{3a/(a+J-1)}\right).
$$

One can also use the [earlier translation bound](young-translate.md#5-consequence-for-a-hypothetical-cheap-subsequence)
directly for the qualitative result. A subsequence of circuits with
$G_\epsilon(n)=O(n\log n)$ would give $O(\log P)$ translation overhead
for every $P$. For each fixed $J$ and large $\ell$ take a size on
that subsequence large enough to satisfy the first hypothesis.
The second holds automatically for large $\ell$. At the multiple of
129 just chosen the lookup overhead is at most $P^{k_1/J}$.
Letting $J$ increase gives lookup overhead $P^{o(1)}$ on a sequence
of such multiples, contradicting Theorem 7.8 with those translations.

## 7. Mean-square error on the legal columns

Even if we assume only
$$
  \mathbb E_{g\in S_n}\|U|g\rangle-F|g\rangle\|^2
       \le\epsilon^2
$$
including clean workspace, the same lower bound follows for fixed
$\epsilon<1/\sqrt8$. Here the expectation is uniform. In fact let
$P(g)$ be the probability of a correct measured inverse and
$e_g=\|U|g\rangle-F|g\rangle\|^2$. Then
$$
  1-P(g)\le\|SU|g\rangle-U|g^{-1}\rangle\|^2
           \le 2e_g+2e_{g^{-1}}.
$$
The first inequality follows by projecting the output onto the
orthogonal complement of the ideal basis vector. Thus the mean
failure probability is at most $4\epsilon^2$.

Extend $g$ and $Q$ to $n$ positions by fixed points. For the analysis
choose a uniform permutation $B$ of all $n$ slots. Right multiplication
by a fixed permutation is just a reordering of slots. Invert $gB$,
reorder by $Q^{-1}$ as in §2, invert again and reorder by $B^{-1}$.
On the correct branch the two inputs and final output are
$$
                 gB,\qquad (gB)^{-1}Q^{-1},\qquad Qg .
$$
Use full $n$-slot outputs between these calls, without resetting
the padded tail. For every legal $g$, the two ideal inputs are
individually uniform over $B$. By a union bound the mean joint
success probability is at least $1-8\epsilon^2$. Average this
inequality over the favorable event of §4. Some **fixed** wiring
$B$ attains that conditional success rate. The event and wiring
are independent of $Y$, so §4 still applies, with $\beta^2$
replaced by $1-8\epsilon^2$. This proves the corollary.

## 8. Checks and scope

The [finite checks](../../../tests/test_young_lookup.py) exercise
the static wiring, multiple lists, missing hash outputs, canonical
representatives, padding, the parity collision calculation and both
uniform marginals in §7. An $S_3$ example with discarded workspace
attains the swap bound in §2 on the two three-cycles.
They check identities on small analogues. The probability estimates
for large widths are proved in the [hash lemma](young-hash.md).
The proof relies on one-line input slots and a cheap tableau swap.
It supplies no exponent for arbitrary input encodings.
