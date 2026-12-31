# A rectangular spectator in permutation coordinates

Consider the [fully matched input](merge-limit.md#2-all-output-orbits-at-once)
with $k$ marks on each side and ordinary type $R=(m^p)$.
The output has a permutation on the surviving edges and two
tableaux for the selected edges. Change the selected pair to
a permutation by an inverse Young transform. In these coordinates
there is a **quasilinear circuit in $k$** for the resulting isometry
whenever $m,p\ge 8k$. In particular it works for a square of side
$8k$. The rectangle is implicit. The generator uses only scalar
arithmetic, small sets of transpositions and changes to a mask.

Write $p_0$ for the desired height and take $0<\epsilon\le1/2$.
The proposed clean cost including the adjoint on the image is
$$
       k\operatorname{poly}\!\left(\log((k+2)mp_0/\epsilon)\right)
$$
bounded-arity gates and qubits, using the
[shared partition simulation](../reductions/shared-partition.md).
There is no restriction on the Fourier types of the marks.

To convert the output back to the explicit orbit labels of
[the rectangle formula](merge-limit.md#1-a-rectangular-input-and-its-opposite-orbit)
requires **one** Young transform on the selected permutation,
controlled by its size $h\le k$. At a square the necessary call
can be capped at $\lfloor 5k/8\rfloor$ by §6. That transform is a
separate cost. The construction does not synthesize the full physical cell
on all input ranks or expose both Young indices of an arbitrary
permutation.

## 1. The isometry on a permutation and a mask

Let $K=\{1,\ldots,k\}$. A record at source $i$ stores its target
and one bit. The set of one bits is $S\subseteq K$. At fixed $S$
a permutation $v$ specifies the selected targets $v(S)$, the
permutation $S\to v(S)$ and the remaining permutation, both read
in increasing orders. Conversely these data recover $v$. Sorting
and joining both ways costs $\widetilde O(k)$ gates. In the proof
we use the single permutation with this mask throughout.

Act on permutation slots on the right. For a set $S$ define
$$
 \begin{aligned}
 J_i^S&=\sum_{j\in S,\ j<i}(j\,i),\qquad
 C_S(q)=\prod_{i\in S}(q+J_i^S),\\
 g_S&=\frac{(-1)^{|S|}C_S(-m)}{C_S(p)},\qquad
 f_S=\frac{C_S(p)}{C_S(p+m)} .
 \end{aligned}                                                    \tag{1}
$$
The empty products are identity. The $J_i^S$ are commuting
Jucys–Murphy elements for the order on $S$. For any total order,
$C_S(q)$ is the sum of permutations of $S$ weighted by
$q^{\#\mathrm{cycles}}$, counting fixed points in $S$. Indeed
the last letter either forms a new cycle or is inserted next
to a previous letter. Consequently $C_S(q)$ is central in that
subgroup and the central factors in (1) for nested sets commute.
We use $m,p\ge k$ in the exact identities, so $g_S,f_S$ are
positive definite by $\|J_i^S\|\le k-1$.

The desired map on a permutation vector $\psi$ is
$$
           W(p)\psi=\sum_{S\subseteq K}|S\rangle W_S\psi,\qquad
           W_S=(g_S f_K)^{1/2}.                                 \tag{2}
$$
Indeed, the selected permutation transform diagonalizes $g_S$
with eigenvalue $\prod_{x\in\mu}(m-c_x)/(p+c_x)$ at shape $\mu$,
where $c_x$ is column minus row. Similarly $f_K$ has eigenvalue
$\prod_{x\in\lambda}(p+c_x)/(m+p+c_x)$ on the input shape.
In [the stacked formula (5)](merge-limit.md#2-all-output-orbits-at-once)
the factor $\sqrt{\binom kh}$ cancels the uniform selection amplitude
for $S$, with $h=|S|$. This gives (2) after changing just the selected
receiver into permutation coordinates. The ordinary carrier pair
is untouched.

Here is a direct normalization identity for every set $T$.
$$
                      \sum_{S\subseteq T}g_S=f_T^{-1}.          \tag{3}
$$
Multiply by $C_T(p)$ and order $S$ before $T\setminus S$ in each
summand. To find the coefficient of a fixed permutation of $T$,
undo the successive cycle insertions outside $S$. A cycle missing
$S$ gives $p$. A cycle meeting $S$ in $b\ge1$ letters gives
$m(-1)^{b-1}$ from $(-1)^{|S|}C_S(-m)$. The insertions are unique.
Summing over the choices on a cycle of length $a$ gives
$p+m\sum_{b=1}^a(-1)^{b-1}\binom ab=p+m$. The result is
$C_T(p+m)$, proving (3) even for real $p\ge k$. In particular
$W^\dagger W=I$.

## 2. A skew generator by subset inversion

Differentiate in $p$ holding $m$ fixed. Put
$$
  \Psi_S(q)=\sum_{i\in S}(q+J_i^S)^{-1},\qquad
  \delta_S=\Psi_S(p)-\Psi_S(p+m).
$$
The first sum is the logarithmic derivative of $C_S(q)$.
The derivatives of $g_S,f_S$ are $-g_S\Psi_S(p),f_S\delta_S$.
For $S\subsetneq T$ put
$$
  R_{TS}=\sum_{S\subseteq U\subseteq T}
               (-1)^{|T\setminus U|}\delta_U,\qquad
  A_{TS}=-\tfrac12 (g_S/g_T)^{1/2}R_{TS}.                       \tag{4}
$$
Complete the other blocks by $A_{ST}=-A_{TS}^\dagger$ and use
zero on the diagonal and incomparable sets. Each $\delta_U$
commutes with $g_T,g_S$ by nesting. No commutativity for
incomparable $U$ is needed.

**Connection.** Equation (2) satisfies
$$
                       \partial_p W=A W .                       \tag{5}
$$
At mask $S$, the blocks arriving from strict supersets contribute
$$
        \tfrac12 W_S\sum_{T\supsetneq S}R_{TS}
          =\tfrac12 W_S(\delta_K-\delta_S)
$$
by subset inversion. For the blocks arriving from strict subsets
use (3) and its derivative.
$$
 \begin{aligned}
 \sum_{V\subsetneq S}g_V R_{SV}
    &=\sum_{U\subseteq S}(-1)^{|S\setminus U|}
                    f_U^{-1}\delta_U-g_S\delta_S\\
    &=-\partial_p g_S-g_S\delta_S=g_S\Psi_S(p+m).
 \end{aligned}
$$
Their contribution is therefore $-\tfrac12 W_S\Psi_S(p+m)$.
The two expressions add to
$\tfrac12 W_S(\delta_K-\Psi_S(p))=\partial_p W_S$ as claimed.
At $p\to\infty$, $W_\varnothing\to I$ and every other block
vanishes. This supplies the initial state, with all bits zero.
The skew equation evolves a full unitary even though (5) prescribes
only its action on this one input mask.

## 3. A convergent expansion on local records

For a square set $s=\sqrt{m/p}$, so $0\le s\le1$ in the forward
circuit. For a rectangle take $0\le s\le s_0=\sqrt{m/p_0}$.
We first calculate in $s$. Put $\theta=\arctan s$ for the time
change used below. In (4) expand the resolvents.
$$
 \delta_U=\sum_{\ell\ge0}(-1)^\ell
     (p^{-\ell-1}-(p+m)^{-\ell-1})
        \sum_{i\in U} (J_i^U)^\ell .
$$
A term in the inner sum is an ordered word of swaps
$(j_1\,i)\cdots(j_\ell\,i)$ with all $j_a<i$.
At $\ell=0$ retain $i$ with the identity word.
Let $H$ be the support of the tuple $(i,j_1,\ldots,j_\ell)$,
including repeated sites just once. Its coefficient in the subset
sum $R_{TS}$ has indicator
$$
                      H\subseteq T,\qquad T\setminus S\subseteq H .
$$
Indeed the alternating sum over $U$ containing $S\cup H$ vanishes
unless $S\cup H=T$. Thus at mask $S$ the tuple moves exactly
$D=H\setminus S$ from zero to one. Reject $D=\varnothing$.
Write $d=|D|$, so $1\le d\le\ell+1$.

Order $S$ first, followed by $D$ in increasing order, in the
ratio $g_S/g_T$. For $i\in D$ put
$$
              X_i=\sum_{j\in S\cup\{a\in D:a<i\}}(j\,i).
$$
In particular all of $S$ is eligible, even names larger than $i$.
Then
$$
     (g_S/g_T)^{1/2}
       =s^{-d}\prod_{i\in D}
                 (1+X_i/p)^{1/2}(1-X_i/m)^{-1/2}.              \tag{6}
$$
After applying the swap word, apply these factors in a fixed order
and finally change the mask. The factors in (6) commute by the
chosen JM order. None of the swaps moves a mask bit.

Draw the tuple uniformly with replacement from $K$, rejecting
invalid inequalities. This contributes $k^{\ell+1}$ to the
coefficient converting its expectation to the original sum.
After removing an overall $k$, the signed coefficient of the
word and the product of binomials in (6), in the **increasing**
variable $s$, is $(-1)^\ell$ times
$$
 \begin{aligned}
 b_{\ell d}(s)
 &= (k/m)^\ell s^{2\ell-1-d}
                  [1-(1+s^2)^{-\ell-1}]\\
 &= (k/m)^\ell s^{2\ell+1-d}
                  \sum_{a=1}^{\ell+1}(1+s^2)^{-a}.              \tag{7}
 \end{aligned}
$$
The minus sign in (4) canceled the sign of $dp/ds$.
The second expression is regular at zero, including
$b_{01}=1/(1+s^2)$. On a square it is at most
$(\ell+1)(k/m)^\ell$. Use the skew completion with the
negative adjoint of the entire increasing-mask block.

For general dimensions use time $\theta$ from $0$ to
$\arctan s_0$. The new coefficient, without the sign, is
$$
  (1+s^2)b_{\ell d}(s)=
    (k/p)^{\ell-(d-1)/2}(k/m)^{(d-1)/2}
                          \sum_{a=0}^{\ell}\cos^{2a}\theta .
$$
Thus with $\rho=k/\min(m,p_0)\le1/8$ the bound is
$(\ell+1)\rho^\ell$ on the entire path. Rescaling this last
time interval to $[0,1]$ costs at most a factor $\pi/2$.
The truncated time formulas have Lipschitz constants bounded by
$2^{\operatorname{poly}(\log((k+2)mp_0/\epsilon))}$ since the
largest tangent is $\sqrt{m/p_0}$ and the powers of $s$ in
the second line of (7) are nonnegative integers.

## 4. Uniform cost even on repeated indices

We verify the local block condition of the shared partition
theorem. A block of scale $B$ means that the corner with clean
auxiliaries is the specified operator divided by $B$.
For each fixed tuple, choose a nonempty subset $D$ of its
distinct support. Implement the mask test that exactly the
bits of $D$ are zero on $H$, and flip these bits on success.
This is a partial isometry of scale one for a specified $D$.
One may sum the choices by $\ell+1$ fair bits, requiring
padding bits to vanish. This charges $2^{\ell+1}$ in scale.

Expand both factors for each $i$ in (6) by the ordinary binomial
series. Each absolute binomial coefficient is at most one.
To apply $X_i/k$ use a fresh uniform draw $j$ from $K$,
test membership in $S\cup\{a\in D:a<i\}$, and swap the
target data of $i,j$ on success. The test precedes all mask
changes. Every draw gives a contraction, including when it
repeats a previous name. The sum of absolute scales per factor
is bounded by $\sum_{a\ge0}\rho^a=(1-\rho)^{-1}$.
Consequently, apart from the exterior $k$, the time rescaling
and the skew completion, the total scale at order $\ell$ is at most
$$
        2^{\ell+1}(\ell+1)\rho^\ell(1-\rho)^{-2(\ell+1)} .       \tag{8}
$$
The geometric ratio apart from $\ell+1$ is
$2\rho/(1-\rho)^2\le16/49<1$.
These estimates apply on the entire record space with arbitrary
target strings. The swap and test formulas preserve the permutation
subspace and its orthogonal complement.

Take $L=2+\lceil\log_2((k+2)mp_0/\epsilon)\rceil$.
Cut $\ell$ and each binomial degree at $q=\lceil C L\rceil$
for a sufficiently large absolute constant $C$. The discarded
word orders have total scale bounded by the tail of (8).
For $\ell\le q$ the binomial tail is bounded by (8) times
$2(\ell+1)\rho^{q+1}$, by summing first at a discarded factor.
Including $k$ and both directions gives uniform generator error
at most $\epsilon/3$. The corresponding propagators differ by
at most this much by Duhamel since both generators are skew.

To implement this expansion, use exactly $N=(q+1)(1+2q)$
independent site draws. Ignore unused draws. The first $q+1$
suffice for a word, and each possible moved site receives two
length-$q$ lists for the factors in (6). For a fixed array of draws
the remaining sum is a local block at an absolute constant scale.
Prepare $\ell$ according to the upper bounds (8), choose the bits
specifying $D$, and prepare the two degrees for each site of $D$
with weights proportional to $\rho^a$ on $0\le a\le q$. Insert
the remaining ratios by a controlled scalar of magnitude at most
one, including the binomial coefficients, signs, the degree
normalizers and the ratios of (7) or its time change to the
majorants. Choose the forward or negative adjoint block with equal
weights. Computing a signed average by preparing, selecting and
reversing uses only $\operatorname{poly}(L)$ gates per fixed array.
The choice of $D$ is external to the data mask, so its preparation
is reversible even on a branch that changes the mask. The failure
block may retain test results. Small coefficient tables, products
and positive square roots take polynomially many bits in $L$ and
the requested local precision. Nonzero preparable weights are at
least $2^{-\operatorname{poly}(L)}$ before the scalar attenuation.

## 5. Converting the tuple average to shared partitions

Condition the $N$ draws on the number $a$ of distinct names.
Their set $e$ is a uniform $a$-subset of $K$. Given $e$, the
tuple is uniform on all onto words of length $N$ on $e$.
Let $P_a$ be the probability of this count. If $C(b,u)$ counts
completions with $b$ slots left and $u$ names still missing, then
$$
      C(0,u)=[u=0],\qquad
      C(b,u)=(a-u)C(b-1,u)+u C(b-1,u-1),
      \qquad P_a=\binom ka C(N,a)/k^N .
$$
Omit out-of-range terms. This gives a coherent sampler on the
given names with $\operatorname{poly}(L)$ arithmetic and gates.
Conditional expectation of the skew block uses the same scale
by preparing and undoing the sample. Every repeated appearance
of a name acts on the **same** physical record.

Let $B$ be the constant scale of §4 including the time change
and skew completion. At arity $a$, $1\le a\le\min(k,N)$, the
coefficient per support is
$$
          \frac{k B P_a}{\binom ka}
             =\frac{a B P_a}{\binom{k-1}{a-1}} .
$$
Use a common public budget $\gamma=NB$ and attenuate by
$aP_a/N$. This is exactly
[the required normalization (1)](../reductions/shared-partition.md).
All other hypotheses hold by §§3–4. For example one may use
the shared simulation at error $\epsilon/(10mp_0)$ so its precision
parameter already covers the bit lengths of both dimensions.
Reserve the remaining error for synthesis and sorted joins.
This proves the stated cost.

## 6. A smaller transform for the explicit receiver

For the square $p_0=m\ge8k$, the selected count is dominated by
a binomial variable with parameters $k,9/16$. To see this, take
a unit input with any reference. For a fixed mask on all sites
except $i$, the relative probability of including $i$ versus
omitting it is at most
$$
           \frac{m+k}{p_0-k}\le \frac97 .
$$
Indeed at $T=S\cup\{i\}$ we have $g_T/g_S=(m-X_i)/(p_0+X_i)$
by (6), with $\|X_i\|\le k-1$. This gives the same upper bound
in operator order for $W_T^\dagger W_T$ relative to
$W_S^\dagger W_S$. Summing over unspecified bits bounds the
conditional inclusion probability given any initial segment by
$9/16$. Generate the bits in order with uniform random numbers.
Testing each number against $9/16$ instead dominates each bit.
Thus the usual binomial tail bound gives
$$
              \|\Pi_{h>5k/8} W\|^2\le \exp(-k/128).
$$
These probabilities are used only in the analysis.

When $2\exp(-k/256)\le\epsilon/3$, use the controlled transform
on sizes up to $\lfloor5k/8\rfloor$, with arbitrary unitary
completion on the larger branches. This changes the ideal map
by at most $\epsilon/3$ in operator norm. Use one third of the
error for each of the compressed isometry and the smaller
transform. For the remaining $k=O(\log(2/\epsilon))$, the
[polynomial Young transform](../hexagon/main.tex) through size
$k$ fits the quasilinear budget including log precision factors.
No recursive call here assumes a rectangular promise on the
selected permutation.

The [small tests](../../../tests/test_merge_square_flow.py)
compare the normalization, the derivative of the stacked isometry,
the ordered evolution and local word expansions. They test the
compressed operation and do not benchmark the shared partition
simulation.
