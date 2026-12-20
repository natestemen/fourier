# The endpoint as the polar factor of two explicit operators

Let $F=F_n(0)$ be the real Young transform, $C=C_n$ the
[signed RSK endpoint](hecke-crystal.md), and $W=F^T C$.
On permutation words alone define
$$
 A=\sum_{1\le i<j\le n}(n+1-j)\big(L_{(ij)}+R_{(ij)}\big),
 \qquad B|w\rangle=\ell(w)|w\rangle ,
$$
where $L,R$ are the regular actions and $\ell$ counts inversions.
For a full-column-rank matrix write $\mathcal P(X)=X(X^*X)^{-1/2}$.
Then
$$
 \boxed{\displaystyle W=\lim_{\tau\to\infty}
            \mathcal P\big(e^{\tau A}e^{-\tau B}\big).}           \tag{1}
$$
There are no shape labels or intermediate RSK calls in the two
operators. The proof uses the Kazhdan–Lusztig basis to track the
sign of every column and gives an operator-norm error bound.
Equivalently the orthogonal factor of positive-diagonal QR of
$e^{\tau A}$ alone converges to $W$ in lexicographic word order.
The conditioning of the product remains a serious circuit obstacle.
Sections 4–5 give a separate test of implementing consecutive
induction stages in word registers.

## 1. A triangular factorization with signed pivots

Put $d=n!$, $m_0=\binom n2$ and $a=FAF^T$. The Jucys–Murphy
eigenvalue formula makes $a$ diagonal. At a pair of tableaux $P,R$
the eigenvalue is
$$
 a(P,R)=\sum_{k=1}^n\big(c(P_{\le k})+c(R_{\le k})\big),\qquad
 c(\lambda)=\sum_{(i,j)\in\lambda}(j-i).
$$
Indeed each transposition occurs once for every prefix containing it.
Moving a corner up in a partition strictly increases $c$. Consequently
componentwise prefix dominance, strict somewhere, strictly increases
this integer score.

There are unitriangular matrices $H$ on words and $G$ on tableau pairs,
and a positive diagonal $D$ on words, such that
$$
                         F H=G C D .                            \tag{2}
$$
Every off-diagonal entry of $H$ takes a word to a shorter word, and
every off-diagonal entry of $G$ takes a pair to a strictly smaller
score. These are two different triangular orders.

To prove this use [He, Hu and Sun, definitions 1.5–1.6, theorems
1.9–1.10 and 2.4, lemma 2.10](https://arxiv.org/pdf/2109.13646).
Write $K'_w$ for their untwisted Kazhdan–Lusztig element at $v=1$
and $\theta(w)=\operatorname{sgn}(w)w$ for the sign automorphism.
The $w$-column of $H$ is $\operatorname{sgn}(w)\theta(K'_w)$.
Its leading word is $w$ with coefficient one, and the other words
are strictly Bruhat smaller.

For $P=P(w)$ and $R=R(w)$, the leading seminormal term of $K'_w$ is
$f_{P^\top,R^\top}$ with coefficient one. All other terms dominate
that pair on **both** tableaux at every prefix, with at least one
strict comparison. The specialization is regular. One can first
use the Laurent-polynomial statement for the Murphy basis, then
project to the seminormal basis by the commuting content projectors.
The normalized content differences for distinct addable cells have
nonzero limits at $v=1$. Sign twist transposes both paths, reversing
dominance. This proves the claimed support of $G$.

Here is the normalization in the orthogonal convention. In shape
$\eta=\lambda^\top$, write $t$ for its row-superstandard tableau.
The sum over its row subgroup acts as $|S_\eta||t\rangle\langle t|$
by the multiplicity-one row-subgroup invariant in shape $\eta$
(also immediate by successive horizontal strips). For $s,u$ of
shape $\eta$, the Murphy element is this sum multiplied on the left
and right by the permutations carrying $t$ to $s,u$, respectively,
using the inverse on the right. The seminormal element $f_{s,u}$
selects the $s,u$ matrix entry. Each of the two transport amplitudes
is positive. In a reduced word taking $t$ to the desired filling,
only swapping at every step can reach it, as any skipped swap would
shorten the permutation. All intermediate fillings are standard
because the crossings reverse only pairs incomparable in the cell
order. Each swap contributes at least $\sqrt{3}/2$. Thus the
leading entry before the twist is positive, and after Fourier
normalization its absolute value satisfies
$$
                      D_{ww}\ge d^{-1/2}(3/4)^{m_0}.             \tag{3}
$$

If $e(T)$ is the row-reading sign, transposing Young matrices under
the sign twist contributes $e(P)e(R)$, as follows directly from the
diagonal and positive swapped entries of the adjacent generators.
The full leading sign is
$$
 \operatorname{sgn}(w)e(P)e(R)=(-1)^{\sum_i(i-1)\lambda_i}.
$$
Indeed, inserting the last letter into a standardized prefix, let
$u$ count larger old letters, $r$ be the terminating row, and $v$
count old cells below it. The insertion sign changes by
$(-1)^{u+v+r-1}$, from placing the new letter at the new cell and
exchanging it along the bump path. The recording sign changes by
$(-1)^v$ and the permutation sign by $(-1)^u$. This proves (2)
including its phases.

## 2. Finite parameter and polar stability

For $0<\epsilon\le1$ a sufficient choice in (1) is
$$
 M=(2+4m_0)^{m_0},\qquad
 \tau\ \ge\ \log\!\left(8d^{3/2} M (4/3)^{m_0}/\epsilon\right)
              =O(n^2\log(n+1)+\log(1/\epsilon)).                \tag{4}
$$
Every entry of $H$ is at most $M$ in magnitude. To see this before
specialization, use the coefficient $\ell^1$ norm of Laurent
polynomials. In $\overline{T_y}$ the total norm at word length
$\ell(y)-r$ is at most $(1+2m_0)^r$. Indeed, multiplying along a
reduced word by inverse generators, each step swaps, or on an
ascent can instead stay with coefficient $v^{-1}-v$. A stay loses
one unit of length and a descending swap loses two relative to
an ascending swap. At most $r$ stays can occur, and their positions
determine the path, giving the bound
$\sum_{j=0}^r\binom{\ell(y)}j2^j\le (1+2m_0)^r$.

Write $u_k$ for the total coefficient norm of the bar-invariant
$K'_w$ at length $\ell(w)-k$. All nonleading coefficients have
strictly negative powers of $v$. Taking the negative-power part
of the bar equation, the conjugates at the same length contribute
nothing. Hence $u_0=1$ and
$u_k\le\sum_{i<k}u_i(1+2m_0)^{k-i}\le (2+4m_0)^k$ by induction.
Specialization and sign twist now give the entry bound.

Define $G_\tau=e^{\tau a}G e^{-\tau a}$ and
$H_\tau=e^{\tau B}H e^{-\tau B}$. Both differ from identity by
at most $\epsilon/8$ in Frobenius norm. In fact all off-diagonal
entries contract by at least $e^{-\tau}$, $\|H\|_F\le dM$, and (2)
and (3) give $\|G\|_F\le d^{3/2}M(4/3)^{m_0}$. Hence
$$
 F e^{\tau A}e^{-\tau B}=G_\tau C D_\tau H_\tau^{-1},\quad
 (D_\tau)_{ww}=D_{ww}\exp\!\big(\tau(a(P(w),R(w))-\ell(w))\big).
$$

For clarity, the polar estimate can be made independently of the
condition number of $D_\tau$. Linearly interpolate each of
$G_\tau,H_\tau$ from identity, denoting the factors by $G_s,H_s$,
and put $X=G_s C D_\tau H_s^{-1}=U S$ with $S$ positive definite.
Then $\dot X=Y X+X Z$ with $Y=\dot G_sG_s^{-1}$ and
$Z=-\dot H_s H_s^{-1}$. In an eigenbasis of $S$, the entries of
$U^*\dot U$ are those of $U^*\dot X-\dot X^*U$ divided by
$s_i+s_j$. The numerators are the skew differences of
$(U^*Y U)_{ij}s_j+s_i Z_{ij}$, so
$$
 \|\dot U\|_F\le 2(\|Y\|_F+\|Z\|_F)\le\epsilon.
$$
Integrate from $U(0)=C$ and use polar covariance under $F$ to
obtain (1) with operator error at most $\epsilon$.

## 3. What remains for a circuit

The two operators have simple descriptions, with $B$
an inversion counter and $A$ a weighted sum of left and right
transpositions. Equation (1) uses **real exponentials**. It does
not give cheap unitary simulation by replacing $\tau$ with $i\tau$.
In fact, for $X=e^{\tau A}e^{-\tau B}$ and
$a_* =2\binom{n+1}{3}$,
$$
                 \kappa_2(X)\ge d^{-1}e^{\tau(2a_*+m_0)} .
$$
Test $X$ on the identity word and take the uniform component.
Test $X^{-1}$ on the normalized sign vector and take the longest
word component. These use the two eigenvalues $\pm a_*$ of $A$.
Thus (4) leaves an exponentially small minimum singular value
relative to the maximum. A useful next target is a circuit for
the polar factor that can ignore the positive diagonal in (2)
without resolving this full singular-value range.

### A continuous QR flow using only the weighted transpositions

Let $\mathcal Q(X)$ be the orthogonal factor of QR with positive
diagonal, using **lexicographic word order**. Then
$$
 Q(t)=\mathcal Q(e^{tA}),\qquad
                      \|Q(\tau)-W\|_{\rm op}\le\epsilon          \tag{5}
$$
at the same finite $\tau$ as in (4). In fact every linear extension
of Bruhat order works. Lexicographic order qualifies since each
length-increasing transposition swaps a smaller earlier letter
with a larger later one. In any such order $H$ is upper unitriangular.
Right multiplication by $H$ and positive column rescalings leave
the QR factor unchanged. Applying (2) gives exactly
$$
                      FQ(t)=\mathcal Q(G_t C).
$$
To quantify the error, interpolate $G_s=I+s(G_\tau-I)$ and write
$G_s C=U_s R_s$ in QR form. The strict lower triangle of
$U_s^T\dot U_s$ equals that of $U_s^T\dot G_s G_s^{-1}U_s$
since $\dot R_s R_s^{-1}$ is upper triangular. Skew symmetry gives
$\|\dot U_s\|_F\le\sqrt2\|\dot G_s G_s^{-1}\|_F\le\epsilon$.
Integration proves (5).

This characterization also gives a bounded, nonlinear evolution
without taking a matrix exponential. Write
$\mathcal J(X)=\operatorname{tril}_{-1}(X)-
\operatorname{tril}_{-1}(X)^T$ using the strict lower triangle.
Differentiating $e^{tA}=Q(t)R(t)$ as above yields the continuous
QR (symmetric Toda) equations
$$
 Q(0)=I,\quad K(0)=A,\qquad
 \dot Q=Q\mathcal J(K),\quad
 \dot K=[K,\mathcal J(K)],\quad K=Q^T A Q .                     \tag{6}
$$
The flow exists for all real $t$ by its QR expression.
Even the triangular operation has an explicit description on words.
Use fixed-width binary letters, with $h=n\lceil\log_2 n\rceil$ bits
read from most significant to least in word order. Let $Z_j$ be
the diagonal sign of bit $j$, and $E_{<j}$ the average conjugation
by independent random $Z$ phases on all earlier bits. For real
symmetric $K$,
$$
 \mathcal J(K)=\tfrac12\sum_{j=1}^h
           \big(E_{<j}(K)Z_j-Z_jE_{<j}(K)\big).
$$
Indeed only the first differing bit contributes. This is a signed
average of phase-modified copies of $K$ with total coefficient
mass $h$, so $\|\mathcal J(K(t))\|_{\rm op}\le h a_*$ throughout.
The unresolved cost is access to $K(t)$. Implementing it by
conjugating $A$ with the evolving $Q(t)$ would recursively call
the very circuit being built. Bounded generator norm alone does
not control that recursion.

### An exact instability even for a single pair of positions

The QR evolution over an additional duration $t$ takes any
orthogonal $Q_0$ to $\mathcal Q(e^{tA}Q_0)$. Since
$W^T A W=\operatorname{diag}(a_w)$ with $a_w=a(P(w),R(w))$,
$W$ is a fixed point. Perturb it on the right by a rotation of
angle $\theta$ between words $v<u$ in the QR order, taking $v$
toward $u$. The changed angle satisfies the **exact** law
$$
              \tan\theta(t)=e^{t(a_u-a_v)}\tan\theta(0)
              \qquad (|\theta(0)|<\pi/2).
$$
Indeed the new first column in this plane is the normalized pair
$(e^{ta_v}\cos\theta,e^{ta_u}\sin\theta)$ and the second follows
by orthogonality and orientation. The same formula applies
simultaneously on disjoint pairs, even if the pairs interlace
in the chosen order.

Take $n=2m$, $m\ge3$. Let $u$ exchange the two halves in order.
Take $v$ to reverse each half separately. Then $v<u$ in **every**
Bruhat-compatible order by the sorted-prefix criterion. Before
the cut the prefix values of $v$ are all smaller. After the cut
its prefix contains the whole low half and the largest $t$ high
letters, while the other prefix contains the first $t$ low
letters and the whole high half. Both words are involutions.
Their two paths coincide within each word. Up to the cut their
shapes are a row for $u$ and a column for $v$. At $k=m+t$ the
shapes are $(m,t)$ and its transpose. Thus, in either path, the
difference of the prefix content sums is
$$
 d_k=\begin{cases}
    k(k-1)&k\le m,\\
    m(m-1)+t(t-3)& k=m+t .
 \end{cases}
$$
For $k\ge2$ this is at least $\binom k2/4$. Consequently even
assigning **arbitrary nonnegative weights** to the two families
of prefix sums leaves an expanding rate at least a quarter of
the resulting generator norm. The norm is the weighted sum of
$\binom k2$, attained on the trivial representation. For the
original weights this gives $\Theta(n^3)$. An adjacent swap
of the identity instead gives a contracting direction.

There is also a structured perturbation. Keep $u$ and now form
$v$ from $u$ by exchanging positions $2,m+2$. It fixes those
two points and exchanges all other pairs, so again both words
are involutions and $v<u$. The recording path of $v$ is
$$
               1,2,1^{m-2},3,2,3,2^{m-3}.
$$
Indeed the low letter $2$ bumps $m+1$, then the letter $1$
bumps both. The returning high letter $m+2$ bumps $m+3$ into
row two, and $3$ then pushes $m+3$ into row three. The rest
append in row two. Against the path $1^m,2^m$ of $u$, summing
both prefix scores gives $a_u-a_v=4m^2+2m-4$. The perturbation
can therefore be the same comparison-controlled rotation of
**two position registers** on every assignment of the other
letters. The smaller-first word in every pair precedes its swap
in Bruhat order. One of these planes alone reaches angle $\pi/4$
from $\tan\theta(0)=\exp(-t(4m^2+2m-4))$.

This is a stability issue for continuing near the fixed point,
including errors more structured than entrywise roundoff.
It is not a lower bound on the precision of a circuit that
preserves the triangular identity, or on general QFT circuits.

## 4. Consecutive induction factors and an exact crossing law

In [prefix-rank coordinates](hecke-crystal.md#1-exact-local-growth-rule),
write $n=m+b$ with $m,b\ge1$. Let $U_{m,b}$ perform the last $b$
signed crystal insertions. The literal batch factor is
$$
 D_{m,b}=F_n^T U_{m,b}(F_m\otimes I),\qquad
 W_n=D_{m,b}(W_m\otimes I).
$$
This section and the next concern implementing each such $D_{m,b}$
as a separate unitary. They impose no lower bound on (1), on
circuits keeping intermediate quantum data between batches, or
on other choices of recording basis.

Take the identity word on $m$ old labels and append $b$ maximal
ranks. Write $\mu+r$ for extending row one by $r$, and $P1^r$ for
adding that path. In the Fourier basis the output $\psi$ is
$$
 F_n\psi=
 \sum_{\mu\vdash m}\sqrt{d_\mu/m!}\sum_{P\in\mathrm{SYT}(\mu)}
                       |P1^b,P1^b\rangle.                      \tag{7}
$$
It is invariant under old-label conjugation and under independent
left and right permutations of the new labels. Let $g$ denote
the measured output word, and $k$ the number of old positions
whose values are new.

**Law of $k$.** Sample $\mu$ with probability $d_\mu^2/m!$.
For each hook length $h_j$ in its first row, independently draw
one of the $b$ new labels with probability $1/(h_j+b)$ each,
or draw nothing with probability $h_j/(h_j+b)$. Count the
distinct labels drawn.

To prove the law fix a set of $s$ new positions, taken last by
symmetry. The probability that $g$ maps this set to itself is
the squared norm of restriction to $S_{n-s}\times S_s$. On this
subgroup (7) restricts, for each $\mu$, to the same matrix entries
in shape $\mu+(b-s)$ times the trivial representation of $S_s$.
These smaller shapes are distinct, so Fourier orthogonality
multiplies the squared norm of each summand by
$d_{\mu+b}/(\binom ns d_{\mu+(b-s)})$. For the event that the
image lies anywhere in the new labels there are $\binom bs$
equiprobable choices. The hook formula therefore gives
$$
 \mathbb E\frac{\binom{b-k}{s}}{\binom bs}
   =\mathbb E_\mu \prod_{j=1}^{\mu_1}\frac{h_j+b-s}{h_j+b}.
$$
These are exactly the avoidance probabilities in the independent
draw model and determine the distribution by binomial inversion.

Taking $s=b$, the no-crossing probability decreases with $b$.
At $b=1$ it is the mean top branching weight
$d_{\mu+1}/((m+1)d_\mu)$, at most $1/2$ since transposition gives
the same mean bottom branching weight. Conditional on $k>0$ the
position of the largest value among the first $m$ is uniform on
$[m]$ by old conjugation. With constant probability it lies in the
first half, so every later old rank differs from its input maximum.
In a fixed layout of disjoint rank registers, any bounded-arity
unitary circuit on clean basis input therefore needs $\Omega(m)$
gates, even with sufficiently small constant error. An untouched bit
cannot change. This last argument uses the same register layout
at input and output.

## 5. A lower bound allowing arbitrary basis encodings

Even with arbitrary injective computational-basis encodings, an
independently compiled $D_{m,b}$ requires
$$
 \Omega\!\left(m^{1/6}\min(b,\sqrt m)^{2/3}\log m\right)          \tag{8}
$$
bounded-arity gates to small constant error. Single-rank stages
thus cost $\Omega(n^{7/6}\log n)$ in total under this requirement.
The proof uses the number of **all** moved old labels, which can
greatly exceed the crossing count.

For a new label $x$ put $J_x=\sum_{i\le m}R_{(ix)}$.
At $x=m+1$ the eigenvalue on each $\mu$ summand of (7) is
$\mu_1$. By symmetry of the suffix and
[Baik, Deift and Johansson's second-moment convergence for the
longest increasing subsequence](https://arxiv.org/abs/math/9810105),
$$
 \|(J_x-2\sqrt m)\psi\|^2
     =\mathbb E_\mu(\mu_1-2\sqrt m)^2=O(m^{1/3})                \tag{9}
$$
for every $x$. Here RSK identifies the longest increasing
subsequence with the Plancherel first row.

For each word let $q$ count the moved old labels. In its permutation
cycles let $\ell_x$ count consecutive old labels immediately after
$x$ until the next new label, allowing a return to $x$. Then
$\sum_x\ell_x\le q$. A star edge that activates a fixed old $i$
inserts it immediately after $x$ by right multiplication.
Activation increases $\ell_x$
by one while preserving $r=q-\ell_x$. Each word has at most one
reverse edge of this kind, since the first successor of $x$ must
be the removed label. Thus the block from one level to the next
has norm at most $\sqrt m$ by its row and column sums. Remaining
edges preserve $q$ and their adjacency has norm at most $q$ on
that level, since only moved old labels can participate.

Fix integers $K,L\ge1$. Let $w_\ell$ be the norm of $\psi$ on
$\ell_x=\ell,\ r\le K$, and $w_{-1}=0$. Project (9) onto these
levels and divide by $\sqrt m$. For $0\le\ell<L$ this gives
$$
 2w_\ell\le w_{\ell-1}+w_{\ell+1}+e_\ell,\qquad
 \|e\|_2\le C_0 m^{-1/3}+(K+L)/\sqrt m .
$$
Indeed all activations and their reverses respect the cutoff on $r$,
and the remaining edges can only come from $q\le K+L$.
Choose $j$ between $\lceil L/2\rceil$ and $L$ with
$w_j\le\sqrt{2/L}$ by normalization. On $[-1,j]$ the discrete
maximum principle bounds $w$ by the chord of its endpoint values
plus the zero-boundary inverse of the second difference applied to
$e$. Each entry of this positive inverse is bounded by $L+1$
(a unit point source gives two linear pieces with slope jump one).
Hence for $0\le\ell\le L/2$,
$$
 w_\ell\le\sqrt{2/L}+(L+1)\sqrt L\,\|e\|_2 .
$$

Take $p=\min(b,\lfloor c\sqrt m\rfloor)$,
$L=\lfloor(\sqrt m/p)^{1/3}\rfloor$, $K=\lfloor\delta p L\rfloor$.
For $0<\delta\le1$ the right side is at most $C_1/\sqrt L$
with an absolute $C_1$. Choose $\delta$ sufficiently small, then
$c$ sufficiently small so $L\ge 2/\delta$. For each of any $p$
new labels the probability of $q\le K,\ \ell_x\le 2\delta L$ is
at most $(2\delta L+1)C_1^2/L\le1/8$. When $q\le K$ at least
half those labels satisfy this length cutoff. Averaging shows
$\Pr(q\le K)\le1/4$.

Finally a word moving $q$ old labels has an old-conjugation orbit
of size at least
$$
       \frac{m!}{(m-q)!\,2^q\lfloor q/2\rfloor!}
                           \ \ge\ (\sqrt m/(2e))^q .
$$
A stabilizer fixes all cycles meeting a new label pointwise. Old-only
nontrivial cycles of lengths $j$ with counts $a_j$ contribute
$\prod_{j\ge2}j^{a_j}a_j!\le 2^q\lfloor q/2\rfloor!$. The last
inequality uses the geometric mean of the largest $q$ integers in
$[m]$. By symmetry every word in such an orbit has the same
probability. Capturing even half the output probability therefore
needs $\exp(\Omega(K\log m))$ distinct basis states. Starting on a
basis word with clean ancillas, each bounded-arity gate multiplies
support by at most a constant, proving (8).
