# Quasilinear Fourier transform with one distinguished point

The [character circuit](word-roof.md) can be extended beyond class
functions. The input here is any superposition of permutations
invariant under conjugation by $S_{n-1}$ fixing $n$. Its amplitudes
can depend on **which cycle contains the distinguished point**.
On this whole subspace the proposed gate bound is
$\widetilde O(n)$, with no assumption on row lengths, column lengths,
or the content of the last cell. The tilde hides fixed powers of
$\log(2n/\epsilon)$. Errors are clean isometry errors with references.

The compressed transform uses the character circuit. Producing both
ordinary Young indices also uses the project's
[uniform tableau preparation](../growth/sparse-tableau.md).
The new step is a pair of two-bit sweeps costing
$\widetilde O(\sqrt n)$ on sparse occupations, including a coherent
choice of their meeting point. This is small enough to erase that
choice by amplitude amplification. A dense sweep would give only
$\widetilde O(n^{3/2})$ by the same argument.

## 1. The open cycle

Label the normalized conjugation orbits by $(j,\rho)$ where $j$ is
the length of the cycle containing $n$ and $\rho\vdash n-j$ gives
the other lengths. Each orbit has size $(n-1)!/z_\rho$. Its clean
preparation and inverse cost $\widetilde O(n)$ by
[cycle compression](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform).
Put $n$ first on its own cycle and use the first $j-1$ elements of
a uniform permutation of the other labels to complete it. Only the
unmarked cycles require removal of rotations and equal-length orders.

The Fourier basis of this subspace has one vector per
$\mu\nearrow\lambda$, where $|\lambda|=n$ and $x$ denotes the
content of $\lambda/\mu$. In the two-index register it is
$$
       |\lambda,x\rangle_{\rm inv}=\frac1{\sqrt{d_\mu}}
          \sum_{P\in{\rm SYT}(\mu)}
             |\lambda,Px,Px\rangle .                            \tag{1}
$$
This follows from multiplicity-free restriction and Schur's lemma.
Appending (1) to compressed labels or undoing it uses paired tableau
preparation. We construct the **inverse** Fourier transform first.

On orbit $(j,\rho)$ the coefficient of the inverse of (1) is
$\sqrt{d_\lambda/(n d_\mu z_\rho)}$ times the trace of a representative
on the $\mu$ diagonal block. By
[Strahov, Theorem 3.2.1 and §4.1](https://arxiv.org/pdf/math/0605029#page=11)
this is obtained by the following two operations.

1. Map $(\lambda,x)$ to $\nu\subseteq\mu$ with amplitude
   $$
       M_{\nu,\lambda x}=
       \sqrt{\frac{d_\lambda}{n d_\mu}}\,(-1)^{\rm ht}
       \frac{\prod_{a\ {\rm sharp}}(x-c(a))}
            {\prod_{b\ {\rm dull},\,b\ne\lambda/\mu}(x-c(b))}.
                                                                  \tag{2}
   $$
   Require that $\lambda/\nu$ contains no two-by-two square and
   set other amplitudes to zero. Height counts vertical adjacent
   pairs in this strip. Sharp cells have neighbors below and to the
   right, dull cells have neither.
2. Set $j=n-|\nu|$ and apply the inverse normalized character table
   on $\nu$ to produce $\rho$, using the scalar identity at size zero.
   The oscillator circuit can use the same size and precision bounds
   through $n$, controlling all conversions on the size.

In particular (2) is unitary with **all** $x$ present, since the
two character bases are orthonormal and step 2 is unitary.

## 2. Two inward sweeps

Use occupation bits $b_t=[t\in\{\lambda_i-i:i\ge1\}]$.
All sites $t<0$ are filled in the empty diagram. The removable
corner $x$ means $b_{x-1}=0,b_x=1$. Write $h_t$ for the number of
removed cells of content $t$. The allowed strips correspond exactly
to binary strings $h$ with finite support satisfying
$$
              h_x=1,\qquad b'_t=b_t+h_{t+1}-h_t\in\{0,1\}.      \tag{3}
$$
Indeed either two removed cells on one diagonal force a square
or there is at most one per diagonal. The difference of consecutive
diagonal lengths gives (3). Conversely the new bits have the same
charge and determine a partition, with the indicated nonnegative
diagonal length differences, hence a subdiagram. Each diagonal
in a partition is an initial segment starting on one of the axes.

Visit sites $t=x-s$ on the left and $t=x+s-1$ on the right, each
in **decreasing** $s$ down to one. Use the site bit $b_t$ on the
left and $1-b_t$ on the right. Start an independent bit at zero for
each sweep. Its input and output are $h_t,h_{t+1}$ on the left
and $h_{t+1},h_t$ on the right. In order $00,01,10,11$ with
the traveling bit first, apply respectively
$$
 L_s=\begin{pmatrix}
 a&0&0&b\\0&1&0&0\\0&0&1&0\\b&0&0&-a
 \end{pmatrix},\qquad
 R_s=\begin{pmatrix}
 a&0&0&b\\0&1&0&0\\0&0&-1&0\\-b&0&0&a
 \end{pmatrix},\quad a=\sqrt{1-1/s},\quad b=1/\sqrt s .           \tag{4}
$$
Undo the right complement and apply a common minus. Both traveling
bits finish at one since the last input site in each convention is
zero. Clear them. Sites $[-n-1,n]$ suffice, with fixed tails outside.
For now keep $x$. The output occupations are those of $\nu$.

### Why the products agree

A removed cell at $t$ is sharp when $b_{t-1}-b_t=1$ and dull
when the difference is $-1$, by tracing the boundary. In particular
a vertical link from $t$ to $t+1$ contributes $b_t h_t h_{t+1}$
to the height. The hook formula, canceling factors along the row
and column of the removed corner, gives
$$
       \frac{n d_\mu}{d_\lambda}
           =\prod_{t\ne x}|x-t|^{b_{t-1}-b_t}.
$$
This is also the usual interlacing formula for down transition
probabilities. Thus (2) has magnitude
$$
        \prod_{t\ne x}|x-t|^{(h_t-1/2)(b_{t-1}-b_t)}.           \tag{5}
$$
On either side write $m$ for the local site in the chosen convention,
$u,v$ for the incoming and outgoing traveling bit. For $s>1$ the
magnitude of a legal matrix element of (4) is
$$
  \left(\frac{(s-1)^{v-1/2}}{s^{u-1/2}}\right)^m
                \frac{(s-1)^{(1-v)/2}}{s^{(1-u)/2}} .
$$
Multiplication telescopes the second factor to the inverse square
root of the starting distance. This supplies the outermost filled
tail term of (5). The first factors give all interior differences
in (5) since rightward reflection also complements the occupation.
The last site has $m=0$ and contributes magnitude one.
Each measured output string specifies the entire path by (3), so
there is no sum over unresolved histories for fixed input and output.

For the sign, the parity in (2) is
$$
 \sum_t b_t h_t h_{t+1}+\sum_{t>x}(b_{t-1}+b_t)h_t\pmod 2 .
$$
The terms with $t<x$ in the first sum are exactly the minus signs
of $L_s$. The rest is $1+\sum_{t\ge x} b_t(h_t\lor h_{t+1})$
modulo two, using $b_x h_x=1$. When $b_t=1$, (3) implies
$h_{t+1}\le h_t$, so this becomes the common minus and the signs
of $R_s$. This proves (2) with $x$ retained.

## 3. A sparse implementation of a whole sweep

The initial number of particles to the right of the sea edge and
holes to its left is twice the Durfee size, at most $2\sqrt n$.
Store their positions as sorted lists with padding. Split the two
sweeps at the sea edge, giving at most four segments. Within each
segment complement the site bit if needed so the rare letter is one.
Use memory $1-h$ if the site bit is unchanged from (4), or $h$ if
complemented. The sum of the memory and site occupation is now
preserved. In output order put the emitted site **first** and the
new memory second. Consequently a segment is exactly a left-to-right
chain of nearest-neighbor number-preserving gates, with one extra
input wire at the left for the memory and the final wire at the
right for its output. All other wires shift their interpretation
by one site. A segment has at most $2\sqrt n+1$ particles.
No assumption on spacings is needed.

Divide each gate by its vacuum sign, retaining the product as a
known phase. The gate is identity on vacuum, has sign $\zeta_e$ on
double occupancy and one-particle matrix
$$
       G_e=\begin{pmatrix}\alpha_e&\beta_e\\
                           \gamma_e&\delta_e\end{pmatrix},
 \quad |\alpha_e|=|\delta_e|=1/\sqrt{s_e},\quad
       |\gamma_e|=|\beta_e|=\sqrt{1-1/s_e}.
$$
Here $e$ is the left site of the edge and $s_e$ decreases by one
along the segment. Signs are fixed by (4) and the segment conventions.

### Process particles by rank

For a list $x_1<\cdots<x_k$ process ranks $i=1,\ldots,k$ in order.
Use as interval $[l,r]$ the sites strictly between the **updated**
previous particle and the **unmodified** next particle, using
sentinels outside the segment. Apply the one-particle chain on
this interval to $x_i$, producing $y_i$. If a next particle exists
and $y_i=r$, include the phase $\zeta_r$ for the double occupancy
at the right boundary.

To verify this reordering, follow one computational path in the
edge order. A particle can move left by at most one. If it moves
right, it can continue only until the next original particle is
reached. When it stops at $y_i$, the edge with left site $y_i$
has already been used unless that is the last site. If this was
a collision it has exactly the double-occupancy phase above.
All subsequent active edges for the next particle begin strictly
to the right of $y_i$. Vacuum edges have amplitude one. Conversely
the same rule inserts every skipped vacuum edge into a rank path.
This gives equal path products in both orders, also for adjacent
particles. Each update is a unitary on an interval determined by
two untouched neighbor registers. In particular no occupied run
boundaries or original positions survive as extra labels.

### A one-particle chain in polylogarithmic gates

Use the identity when $l=r$, still including any boundary collision
phase. Set $\delta_{l-1}=\alpha_r=1$
and $p_l=1$, $p_y=\prod_{e=l}^{y-1}\gamma_e$. The entry from $x$
to $y$ is
$$
 \begin{cases}
  0 & y<x-1,\\
  \beta_{x-1}& y=x-1,\\
  \alpha_y\delta_{x-1}\prod_{e=x}^{y-1}\gamma_e & y\ge x .
 \end{cases}                                                    \tag{6}
$$
The diagonal and the upper neighbor are partial permutations with
computable weights. On $y>x$ the entries factor into
$\alpha_y p_y$ and $\delta_{x-1}/p_x$. There is no division by zero
since $x<r$ and only the final edge can have $s_e=1$.
Put $s_r=s_{r-1}-1$. The squared magnitudes on the row and column
sides of any strictly lower rectangle are respectively
$$
  \begin{cases}1/s_l& y<r,\\s_r/s_l&y=r,\end{cases}
  \qquad
  \begin{cases}1&x=l,\\s_l/(s_x(s_x+1))&x>l.\end{cases}          \tag{7}
$$
These follow from $p_y^2=s_y/s_l$. On any consecutive interval the
masses are elementary telescoping sums, so count-controlled binary
splitting prepares either normalized vector in polylogarithmic
gates. The signs of the products are powers of a fixed sign per
segment. Terms of zero mass are skipped.

Split the lower triangle by the most significant differing bit of
$x,y$. At each bit the rectangles have disjoint row intervals and
disjoint column intervals, even after clipping to $[l,r]$.
Every rectangle is a rank-one submatrix of a unitary, so the product
of the two norms is at most one. A unit-normalization block encoding
of their direct sum follows by recovering the common high-bit prefix,
checking the source half, unpreparing the column vector, attenuating
the zero component by the product of the norms and preparing the
row vector on the target half. Use an orthogonal failure flag on
any failed check. The prefix is recoverable from the target.
This costs polylogarithmic gates including reversible arithmetic.
Combine all levels and the two sparse diagonals by a uniform selector.
The resulting block is exactly (6) divided by $O(\log n)$ in the
ideal arithmetic model.

For precision, a known scaled isometry with amplitude $1/a$ can
be made deterministic by first reducing its amplitude to
$\sin(\pi/(4q+2))\le 1/a$ for $q=O(a)$, using one more flag.
Use $q$ ordinary amplitude-amplification steps with reflections
about clean input and successful output. The two-dimensional
rotation applies on every singular direction with the same phase.
This works with $a$ a public upper bound and one common schedule.
For (6) the input reflection tests membership of the index in the
interval and clean work. All valid rotations, signs and tests use
polynomially bounded integers and rational squared masses of
logarithmic bit length before angle synthesis. Use precision
$\epsilon/\mathrm{poly}(n)$ per elementary step and the hybrid
bound on the full gate sequences. The interval parameters are
unmodified controls throughout.

The rank schedule has a public $O(\sqrt n)$ capacity and reads
each rank and its immediate neighbors on fixed wires. Reindexing,
segmented compaction, reflection, and inserting or removing the one
memory wire cost $\widetilde O(\sqrt n)$ by sorting. The particle
count of each segment including memory is conserved and can be
cleared before exporting the new memory. This proves the claimed
sparse gate cost including erasure.

## 4. Erasing the distinguished content

Use $(\lambda,x)$ in place and clear any redundant $\mu$ first.
Run the sparse sweeps and return the lists in canonical sorted
order with zero padding independent of $x$.
Use a power-of-two register of size $D\in[2n,4n)$ for $x$. A
Hadamard transform and the zero block of that register give
**exactly $M/\sqrt D$** by (2). The output has no remaining
records apart from $\nu$. Test valid input by the charge, weight
$n$ and the removable-corner pattern at $x$, all computable on
the short lists by sorting and binary arithmetic. In particular
weight is the sum of occupied positions above the edge minus the
sum of missing negative positions. No dense tableau or character
circuit is inside the amplification. The same scaled-isometry
argument costs $O(\sqrt n)$ calls at $\widetilde O(\sqrt n)$
each. The target is unitary, so it applies to arbitrary
superpositions of corners, shapes and references.

Only now expand $\nu$ to a dense encoding if needed. The inverse
character transform and orbit expansion are each used once.
Reversing gives the forward circuit, followed by (1) if ordinary
indices are wanted. The [finite checks](../../../tests/test_word_mark.py)
compare the entire matrix to traces of Young blocks through $n=8$
and compare compressed particle updates to the literal gates.

## 5. Scope

This gives a noncentral extension at the same exponent as the
character circuit. At $n=3$ it distinguishes the transposition
fixing 3 from the class of the two transpositions moving 3.
With several marked points, deleting the unmarked cycles still
leaves a permutation of the marks as well as the intervening
path lengths. On the Fourier side two skew paths can already
differ. Formula (2) and the single meeting point in (4) have
only been established here for one mark. Using one full sweep
and amplification per mark would also lose the gate target.

## 6. A sufficient many-point case with no closed cycles

There is a specific way to scale the target to unrestricted inputs.
Take $m$ marks **first** and $m$ ordinary points last, numbering
each half from 1 to $m$. The only orbits needed have one ordinary
point between successive marks and no unmarked cycles. For the
permutation $g$ describing which mark comes next, the normalized
orbit is
$$
      V|g\rangle=(m!)^{-1/2}\sum_{u\in S_m}
        |(g u^{-1}\oplus u)w\rangle ,                          \tag{8}
$$
where $w$ exchanges the halves. The arrow out of mark $i$ goes
to ordinary point $u(i)$ and then to mark $g(i)$. Sorted joins
implement $V$ and its inverse on the image. Only the two-index
Fourier transform on these orbits would be needed. **Two** calls
including an adjoint suffice. This is a conditional reduction.

Write $b_{\mu,P,Q}=F_m^\dagger|\mu,P,Q\rangle$. In the ordinary
Young output basis one has
$$
    F_{2m} V b_{\mu,P,Q} =
       \sum_{\lambda,A,B} z^\mu_{\lambda,A,B}
                     |\lambda,P A,Q B\rangle .                 \tag{9}
$$
Here $A,B$ are suffix paths of shape $\lambda/\mu$. The normalized
amplitudes $z^\mu$ are entirely independent of both tableaux.
Indeed multiplying (8) on the left or right on the marks effects
the same regular actions on $g$ (on the right change the variable
$u$). Thus (9) follows by Schur's lemma for the product of the
two marked groups. After extracting both prefixes, prepare that
same spectator beside the fixed row-reading and column-reading
tableaux by the [signed orbit seed](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
and (8)–(9). Running the latter preparation backwards clears the
spectator. This also fixes phases between different $\mu$.

For a check on the degrees of freedom, its shape marginal is
$$
        \Pr(\lambda\mid\mu)=
          \frac{(m!)^2 d_\lambda c^\lambda_{\mu\mu}}
               {(2m)!\,d_\mu^2}.                               \tag{10}
$$
To see it, restrict $[\lambda]$ to both halves. On distinct types
the average of $\rho_\alpha(u^{-1})\otimes\rho_\beta(u)$ vanishes
by orthogonality. At $\alpha=\beta=\mu$ it gives the exchange of
the two standard indices divided by $d_\mu$. The matrix of $w$
is that exchange times an involution on the LR copies. Their
product leaves $\rho_\mu(g)$ in the first factor, identity on the
second and the involution on copies, all divided by $d_\mu$.
Relative to the smaller Fourier normalization the scalar is
$m!\sqrt{d_\lambda/((2m)!d_\mu)}/d_\mu$. Multiply its square
by the squared Frobenius norm $d_\mu c^\lambda_{\mu\mu}$ of
the identity and involution. This proves (10) without requiring
a circuit for an LR basis.

The order of the marks is significant. The natural extension of
(1) would place the **unmarked** labels first, in which case the
visible prefixes are paired and the two desired indices are in
skew suffixes. Formula (9) needs the opposite order or a circuit
implementing the change. The proof here does not supply that
change or a simultaneous transform of all open paths. Even in
(8) their successor permutation remains arbitrary. The
[small calculation](../../../tests/test_word_mark.py) checks the
two exposed indices, relative phases and common spectator directly
on orbits through $2m=6$.
