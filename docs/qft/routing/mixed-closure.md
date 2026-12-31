# Mixed paths near a reference partition

The [joint circuit](joint-seed.md) charges for each distinct row
length of one endpoint. For the second path left by a row cut we
can instead charge for the plateaus of **a nearby reference**.
Moreover we can count only the holes in a chosen group of strips,
even when that group lies at the far end of the path. This does
not assume a simple intermediate partition.

Fix column rank $d=O(K)$ and $O(K)$ vertical strips. Use the
[signed seed](rounded-seed.md#1-the-seed-and-concatenation)
$B_v e_\omega$ for a path $v:\alpha\to\omega$. Let
$g\ge1$ bound the number of plateaus of a reference (include
padded zeros). All widths are $O(K)$. Write
$\operatorname{dist}(X,Y)=\sum_i |X_i-Y_i|$ after padding.

Suppose a public pattern cuts the path into a constant number
of intervals. In each interval choose either particles or holes,
so a strip of height $a$ has charge $a$ or $d-a$, respectively.
Assume that the following sum is at most $M$.

* The distance from **one** original endpoint to a known partition
  with at most $g$ plateaus.
* The total charge of the path in the chosen pattern.

The controls, including the endpoints and reference, may be
coherent. The number of intervals can be larger provided the
bound below is multiplied by that number with a common cap.
One can also use horizontal strips by signed transposition. Under
the Bell, reset and boxed estimates in
[§4 of the joint construction](joint-seed.md#4-from-two-paths-to-one),
for $0<\gamma<\delta/12$ and $M\le O(K^2)$ the proposed cost for
a constant number of intervals is
$$
 \widetilde O\left(
 K^{3-2\gamma}
 +g K^{3-\delta}
 +g \sqrt K M^{5/4}
 +K^{1/3}M^{4/3}+K^2\right).                                 \tag{1}
$$
One can alternatively replace $g\sqrt K M^{5/4}$ by
$g M(g+\sqrt{gM})$ using the
[edit-neighborhood estimate](rectangle-mass.md#5-open-growth-near-a-diagram-with-few-plateaus).
When using that estimate without packing the reference, use
$gK^{(1+2\gamma)(3-\delta)}$ for the reset term.
Tildes suppress polylogarithms in $K/\epsilon$. Use fixed gates and
clean vector error on the promise, including references.

## 1. A common lower approximation

Suppose $X$ is arbitrary and $Y$ has $g$ plateaus. On each row put
$$
   z_i=(Y_i-X_i)_+,\qquad
   b_i=\max(0,Y_i-\operatorname{up}(z_i)),\qquad
   P_i=\max_{j\ge i} b_j ,
$$
where $\operatorname{up}(0)=0$ and otherwise round up to the next
power of two, including equality. Then
$$
 P\subseteq X\cap Y,\qquad
 |X|-|P|\le \operatorname{dist}(X,Y),\qquad
 \#\{\text{positive parts of }P\}=O(g\log(2K)).
$$
The last count is of distinct lengths. Both $X$ and $Y$ dominate
the suffix maxima by monotonicity. Since $P_i\ge b_i$, on a
row where $Y_i>X_i$ the shortfall from $X_i$ is at most $z_i$.
On the other rows it is at most $X_i-Y_i$. There are
only logarithmically many candidate values per reference plateau
and suffix maxima introduce no new values. Everything takes a
reversible scan and can be uncomputed from the same controls.

## 2. A positive interval at an arbitrary nearby endpoint

Let $a:X\to Z$ be a positive interval with at most $M$ boxes and
$\operatorname{dist}(X,Y)\le M$. Compute $P$ as above. Add a known
path $f:P\to X$, growing every unfinished row by one at each step.
After $j$ steps the row lengths are $\min(P_i+j,X_i)$. Pad this
path to a public $O(K)$ length. The combined path $fa$ has
$O(M)$ letters and has a controlled number of starting plateaus.
Prepare $B_{fa}e_Z$ by the joint construction.

By [concatenation](rounded-seed.md#1-the-seed-and-concatenation)
the output is $(B_f\otimes I) B_a e_Z$. Remove $B_f$ on the
**whole** irrep, using a column reset on the prefix and $f$ rows,
the adjoint of the independently prepared $B_f e_X$ at highest
weight, and the inverse reset on the ordinary copy of $X$.
The second preparation also starts at $P$ and has area $O(M)$.
The two transfers use the same irrep matrix units, so the unknown
index and all entangled tail factors survive. The label $X$ must
be available as a control until the adjoint is complete. This
argument handles an arbitrary, coherent $X$. A final nearby
endpoint works too by [tensor reversal](physical-bell.md#5-reversing-a-restricted-preparation).

For the cost use the packed version of the joint construction
with an independently generated opposite path on intervals
of length $\lceil K^{1-2\gamma}\rceil$. Its localized construction
uses $\widetilde O(K^{3-2\gamma})$ gates. The auxiliary carrier
transfers for $O(M)$ active letters use
$\widetilde O(K^{1/3}M^{4/3}+M^{3/2})$ by the
[boxed action](boxed.md). After packing, each joint call has side
$O(K)$ and at most $O(g\log K)$ nonempty levels. The empty-base
cost $M^{3/2}$ is absorbed by $\sqrt K M^{5/4}$. None of the
dense middle paths have been copied to an extra output.

## 3. Switching between particles and holes

Let $a_j$ count the steps tagged as holes before vertex $X^j$.
The effective displacement from $X^0$ to $X^j-a_j{\bf1}$ is
at most the charge accumulated so far in $\ell_1$. Indeed a
hole step after the uniform shift subtracts just the omitted
rows. If the given reference $Y$ approximates the endpoint at
index $l$, put
$$
                Y^j=(Y+(a_j-a_l){\bf1})_+ .
$$
Clipping to the allowed interval of row lengths does not increase
the distance to $X^j$. Hence every cut vertex has a reference
with at most $g$ plateaus and distance at most $M$. No reference
depends on a consumed interior path. For a positive interval use
§2. For a hole interval apply
[the signed complement](joint-seed.md#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
on that interval alone. With fixed width $A$ at the start the new
vertices are $A+i-X^{j+i}_{d+1-r}$ in row $r$. The new initial
reference is the same rotated complement of $Y^j$ in width $A$.
The distance is unchanged, and the new mass is the hole charge.
The physical table transformation reverses all columns and only
the prefix rows, then flips every bit. Include the sign
$(-1)^{\sum_x(\binom x2+\binom{d-x}2)}$ over the prefix and tail
row degrees with repetitions. It can be applied before consuming
the path.

Compose the resulting whole-irrep maps in reverse interval order.
A copied interior cut is cleared against the highest column counts
during the transfer, before restoring the index. This is the same
[header cleanup](rounded-seed.md#4-a-faster-family-without-the-rounded-call)
as for localized segments. At a horizontal interface use both
chain parities and the occupied-table parity from the
[signed transpose](collective-reset.md#5-a-sufficient-block-preparation).
Apply chain parities before consuming their labels. In a hybrid
argument every inverse is compared only on the ideal image of
the corresponding forward map. Polynomial error division and
the extra log factor in the anchor count fit (1).

## 4. Where this saves a power

Set $p=\lceil K^{1-\gamma}\rceil$, $B=K/p$ and $G=O(B^a)$.
For $O(G)$ calls of this kind with $M=O(KGp)$ and $g=O(G)$,
the sum of the boxed open terms in (1) is
$$
    \widetilde O\left(G^2\sqrt K (KGp)^{5/4}\right)
       =\widetilde O\left(K^3 B^{-5/4+13a/4}\right).
$$
For $a<1/13$ the displayed cost and the remaining terms of
(1), including the $G$ repetitions of the reference construction,
beat $K^2p=K^3/B$ by a fixed power. This covers an auxiliary
conversion in a fused pass. It does not imply that the original
balanced staircase has $G$ coarse plateaus. The prescribed
staircase of $B$ comparable steps cannot be replaced by a
$B^{1/13}$-plateau anchor at cost $O(KGp)$.

For a single call with $M=O(Kp)$ and $g=O(B^a)$, using the
edit-neighborhood estimate gives a power saving for $a<1/3$.
In particular the **actual** endpoint may already have
$\Theta(B)$ or more plateaus when it is close enough to a
simpler reference.

## 5. Balanced columns with the full count of distinct lengths

Take $k\ge 6$ even, $q=K=kt$, and $t\ge k-2$ even. Set
$s=\lfloor t/(k-2)\rfloor$ and $r=(q-(k-2)s)/2$.
Use $k$ plateaus, counting the zero tail. Their widths in
$\theta$ are $(k-1)t,(k-2)t,\ldots,t,0$ and their heights are
$r,r,s,\ldots,s$. Take
$$
      \Lambda=\theta+(t^q),\qquad
      \beta=((2t)^{q/2}),\qquad m=qt .
$$
These are the same carrier, strip lengths, mass and plateau count
as in the [equal-height staircase](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities).
Only the distribution of plateau heights has changed. On this
family **every path** of the prescribed lengths has proposed cost
$$
                            \widetilde O(m^{3/2}) .              \tag{2}
$$
Here $k\asymp K^\gamma$, $0<\gamma<\delta/12$, and we use the
edit-neighborhood estimate. Indeed truncating the last $(k-2)s\le t$ rows
of $\theta$ costs at most $Kt=m$ edits and leaves just two
positive plateaus. The lower anchor can be that truncation itself.
Both positive calls in §2 have mass at most $2m$. The localized
reference term $K^{3-2\gamma}$ and the reset term
$K^{(1+2\gamma)(3-\delta)}$ fit (2). There is no carrier-packing
term in this version, since the uncompressed reference is allowed
in the edit-neighborhood bound. With only the packed boxed argument
the allowance is $\widetilde O(\sqrt K m^{5/4})$. These give
factors $\sqrt k$ and $k^{1/4}$ below $K^2t$, respectively.

The multiplicity promise is nonempty and grows. The skew diagram
has two disconnected rectangles $(t^r)$ and $k-2$ squares or
rectangles $(t^s)$, all with disjoint rows and columns. The large
pair can supply $((2t)^r)$ by highest-weight addition. Every four
smaller factors can supply $((2t)^{2s})$ in at least
$\binom{t+s}s$ ways. For each partition $A$ in their $t$ by $s$
box, the product of two factors contains
$(t+A_1,\ldots,t+A_s,t-A_s,\ldots,t-A_1)$ by
[rectangle duality](../recoupling/crossed-hahn.md#1-statement).
This constituent is self-complementary in the target rectangle
and contributes with the same constituent from the other pair.
Any leftover pair supplies $((2t)^s)$ by highest-weight addition.
Vertical concatenation then gives at least
$\binom{t+s}s^{\lfloor(k-2)/4\rfloor}$ copies of $\beta$. In particular the
saving holds with the prescribed column-reading line in every
copy. These choices allow powers of two for both $k$ and $t$.

Equation (2) solves the one-path seed directly. It need not
output the particular hit history of $W_\theta$. The argument
gives no comparable bound when all $k$ plateaus have height $t$.

[The checks](../../../tests/test_mixed_closure.py)
test the approximation, signed complements and removal of a
common prefix on full finite columns, and enumerate the carrier
multiplicities in small examples.
