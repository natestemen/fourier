# Batched induction for the symmetric-group QFT

Research note, 14 December 2026. The two-insertion case admits a single
stream with one local matrix per letter. The same construction works for
any number of insertions in the symmetric and alternating sectors. A
separate reduction handles **every** sector with at most $2\sqrt b$
signed strips per batch of $b$ letters. These are research derivations
with dense checks. This one-axis calculation alone does not give a
subquadratic full-QFT bound. The subsequent [two-dimensional band
construction](../routing/band-grid.md) proposes a separate route to $5/3$.

The useful open problem is now narrower. For a single signed strip of
length $k$ in an ambient word of length $N$, can the transform be done
in $\widetilde O(N+k^3)$ gates? Section 5 shows why that would suffice
for a $\widetilde O(n^{5/3})$ full QFT. Section 6 gives a reason to
work on several **old** letters together as well as several insertions.

## 1. What the pair buys

Let $\lambda$ have size $m$, $N=m+2$, and let $P$ be a standard
tableau of shape $\lambda$. Label the two new domain points by their
distinct images $a,b$ in $[N]$. The other images are in increasing
order. The conventional insertion digits are $a-[a>b],b$.
Right multiplication by the transposition of the two new points
exchanges $a,b$ without changing $P$. Sort the images and Hadamard
the orientation bit. For $a<b$ the two sectors have inputs
$$
  (|a,b,P\rangle+\sigma |b,a,P\rangle)/\sqrt2,\qquad \sigma=\pm1 .
$$

On the output the exchange acts on the two appended **right**
tableau boxes by Young's adjacent generator. A common row forces $+1$
and a common column forces $-1$. For independent boxes of contents
$x,y$ the two paths have relative weights given by the unit vector
$$
 \left(\sqrt{(1+\sigma/(y-x))/2},
       \ \sigma\sqrt{(1-\sigma/(y-x))/2}\right)
$$
in the order $(x,y),(y,x)$, up to overall sign. The phase convention
matters when undoing the sector change. Section 2 fixes it.

For a final shape $\mu$ the two ordinary branching factors telescope.
If $v_\sigma$ is this skew vector and $t_i^{(j)}=(i,\ldots,j)$, the
signed column at output $Q$ is
$$
 \sqrt{\frac{d_\mu}{\binom N2 d_\lambda}}\,
 \langle Q|\rho_\mu(t_b^{(N)}t_a^{(N-1)})|P,v_\sigma\rangle .
$$
Here $d_\mu$ is the number of standard tableaux of $\mu$.
The two lists of adjacent generators admit a descending sweep.
At $j=m,\ldots,1$ apply generator $j$ if $j\ge a$, then $j+1$ if
$j+1\ge b$. This follows by commuting disjoint generators. Preparing
this column with the sorted subset still attached would leave a label
to erase. The stream below consumes the subset directly.

**Example.** Start with $\lambda=(1)$ and append two boxes to reach
$(2,1)$. In order of right paths $(1,2),(2,1)$ by row, the normalized
positive vector is $(1/2,\sqrt3/2)$. The negative vector with the first
coefficient positive is $(\sqrt3/2,-1/2)$. A second Hadamard on output
would give incorrect amplitudes.

## 2. A signed strip of arbitrary size

Use the real Young convention of [the existing induction reference](../../../experiments/streaming_induction.py)
and [Bruinsma, Grinko and Ozols, §5](https://arxiv.org/html/2608.28569v2).
A signed input of size $k$ is a sorted subset of images $I$ with a
normalized superposition of all $k!$ assignments weighted by
$\sigma^{\operatorname{inv}(\pi)}$. The surviving skew diagram is
horizontal (no repeated column) for $\sigma=+1$ and vertical (no
repeated row) for $\sigma=-1$. Call these admissible strips. For
contents $c_1,\ldots,c_k$ of a standard ordering of such a strip set
$$
 v_\sigma(c_1,\ldots,c_k)=
 \sigma^{\#\{i<j:c_i>c_j\}}
 \sqrt{\frac1{k!}\prod_{i<j}\left(1+\frac{\sigma}{c_j-c_i}\right)}.
$$
This fixes the alternating phase relative to increasing content. The
two entries in §1 may both need a sign flip to match this gauge.

Here is a verification. Admissible strips have distinct contents.
Adjacent swaps give exactly the eigenvector ratio of Young's two-by-two
matrix, and forced neighbors have the required sign. An inadmissible
skew shape contains two consecutive boxes in a forbidden column or row
that can be consecutive in some linear extension (they form a cover).
The opposite eigenvalue forces that coefficient to vanish. Connectivity
by adjacent incomparable swaps, all with nonzero off-diagonal entries,
forces every coefficient to vanish. This also proves uniqueness in the
admissible case. To normalize, sum the squared product over permutations
of the contents, before the $1/k!$ factor. Invalid orders have a reversed
neighbor in a forced chain and contribute zero. Multiplication by the
Vandermonde gives the antisymmetrization of
$\prod_{i<j}(c_j-c_i+\sigma)$. Its degree and top term give $k!$ times
the Vandermonde. In particular the squared first- and last-box weights
for a strip consisting of one box of content $p$ or $q$ and $k-1$
other contents $D$ are
$$
 \frac1k\prod_{d\in D}(1-\sigma/(p-d)),\qquad
 \frac1k\prod_{d\in D}(1+\sigma/(q-d)).
$$

For the increasing representative $g_I$ the coefficient of the
signed transform is
$$
 \sqrt{d_\mu/(\binom{m+k}k d_\lambda)}
 \ \langle Q|\rho_\mu(g_I)|P,v_\sigma(\mu/\lambda)\rangle .
$$
This follows either by projecting the ordered insertion formula or
by summing the $k!$ signed permutations. The output label in this
formula is just $(\mu,Q)$ in the stated sector.

### The local rule

Merge the ordered old word with stars at the selected positions. Keep
the old prefix shape $\kappa$ and emitted prefix shape $\nu$.
Consume one letter. For an old box $p$ set $\lambda=\kappa+p$, and
for star set $\lambda=\kappa$. Box variables in rational formulas
denote their contents. In the algorithm use the actual boxes to test
containment. If $\lambda\not\subseteq\nu$, emit $p$ unchanged with
coefficient $+1$. Otherwise put $D=\nu/\lambda$ with $k-1$ boxes,
where $k$ now counts insertions **through this letter**.

* Columns are star and the removable $p$ of $\lambda$ for which
  $\nu/(\lambda-p)$ is admissible.
* Rows are addable $q$ of $\nu$ for which $(\nu+q)/\lambda$ is admissible.
* Form the ordinary interlacing matrix $A$ on precisely those lists.
  For $\sigma=-1$ multiply each row by $(-1)^{\#\{d\in D:d>q\}}$
  and each nonstar column by $(-1)^{k-1+\#\{d\in D:d<p\}}$.
  Emit the selected row $q$ and update $\nu$ to $\nu+q$.

No count register has to remember the overwritten mask. At the matrix
application, $k=|\nu|+1-|\lambda|$ and the control shapes are unchanged.
To invert, remove the emitted box from the new endpoint, repeat the
containment test, apply the transpose in the active case, and undo the
old addition only if the recovered letter is not star. The two final
prefixes erase against the given old endpoint and the emitted endpoint.
Thus the pair transform needs one old word, one output as it is formed,
and no intermediate left tableau. After expanding the skew eigenstate,
the sector bit can be erased by reading the eigenvalue of the first
adjacent generator on that tail coherently. For $k=1$ the sectors
coincide, so use a single convention.

### Proof of the local rule

Let $f_\lambda(z)=\prod_{y\ {\rm removable}}(z-y)/
\prod_{x\ {\rm addable}}(z-x)$. The filtered lists have resolvent
$$
 f_{\sigma,D}(z)=f_\lambda(z)\prod_{d\in D}\frac{z-d}{z-d-\sigma}
               =f_\nu(z)\prod_{d\in D}(1+\sigma/(z-d)).
$$
The second equality uses the one-box update. For the horizontal case
take $L\ge\ell(\nu)$ and pad by zeros. Telescoping row products gives
numerator roots $Y_i=\lambda_i-i$ for $1\le i\le L$ and denominator
roots $X_i=\nu_i+1-i$ for $1\le i\le L+1$. Since
$X_i>Y_i\ge X_{i+1}$, canceling equalities leaves strictly interlacing
lists. A surviving $Y_i$ is exactly a row with
$\lambda_i>\nu_{i+1}$, and a surviving $X_i$ has $i=1$ or
$\nu_i<\lambda_{i-1}$. These are the two admissibility tests.
Transpose and negate contents for the vertical case.

For a single spectator $D=\{d\}$ the update is just
$f_{\sigma,D}/f_\lambda=(z-d)/(z-d-\sigma)$. This is the pair fusion
identity. More generally the filtered residue and reciprocal derivative
weights are
$$
 \alpha'_q=\alpha_\nu(q)\sqrt{\prod_{d\in D}(1+\sigma/(q-d))},
 \qquad
 \beta'_p=\beta_\lambda(p)\sqrt{\prod_{d\in D}(1-\sigma/(p-d))}.
$$
At a surviving $q$ or $p$ the indicated factors are regular. The local
star amplitude is $\sqrt{k}\,\alpha_\nu(q)$ times the signed last-box
coefficient, by deleting the last star in the global formula. This
gives the claimed star column.

For an old letter let $m=|\lambda|$, $N=m+k$, $\mu=\nu+q$.
The increasing representative factors as the previous representative
fixing $N$, followed on the right by
$v=s_{N-1}\cdots s_m$ sending $m$ to $N$. The normalization ratio from
the two global formulas is $\alpha_\nu(q)\beta_\lambda(p)$.
The remaining coefficient is
$$
 K=\langle v_\sigma(D+p),q|\rho(v)|p,v_\sigma(D+q)\rangle .
$$
Suppress the common earlier tableau. Put $J_j=\sum_{i<j}(i,j)$,
which acts in the Young basis by the content of box $j$. Then
$$
 J_N v-vJ_m=\sum_{r=m}^{N-1}(r,N)v.
$$
Both the bra and the transformed ket are signed eigenvectors on
positions $m,\ldots,N-1$, so the $k$ terms have identical matrix
elements. The permutation $(m,N)v$ acts on the last $k$ positions
of the input with character $\sigma^{k-1}$. Thus $(q-p)K$ is
$k\sigma^{k-1}$ times the overlap with the permutation omitted.
This overlap factors into the signed first-$p$ and last-$q$
coefficients through their common normalized $D$ vector. Substitution
gives $\alpha'_q\beta'_p/(q-p)$ with the stated signs after multiplying
by the normalization ratio. Strict interlacing justifies division here.

In the detour case the missing box must be the last emitted box.
It is incomparable with all boxes of $\nu/\kappa$. Moving it past
them requires all off-diagonal branches of the adjacent generators,
with product $\prod_d\sqrt{1-(p-d)^{-2}}$. The strip order is unchanged.
The reciprocal product is $\alpha_\nu(p)\beta_\lambda(p)$ by the
resolvent update and $\beta_{\kappa+p}(p)=1/\alpha_\kappa(p)$.
The coefficient is therefore exactly one.

### Cost today

Compact run lists for the two shapes use $O(\sqrt N)$ records each.
Sorted boundary merges implement the filters. In the horizontal case
only the first row of each equal-length run of the smaller shape can
grow, including a possible new row. Thus the strip is a union of
$O(\sqrt N)$ content intervals. Transpose for vertical strips.
Counts for the alternating sign are lengths of clipped intervals.
The [interlacing implementation](../../../subcubic-qft-theorem.tex) gives
$\widetilde O(\sqrt N)$ gates per letter, or
$\widetilde O(N^{3/2})$ per strip under that draft's arithmetic model.
This is too expensive for short strips. For pairs the main result is
the exact fusion law, not an improved gate count.

To expand the final skew vector, prepare the last-box distribution
above and recurse after deleting that box. Its probabilities are the
residues of $\prod_{d\in T}(1+\sigma/(z-d))$ divided by $\sigma |T|$
for the remaining strip $T$. Each consecutive chain telescopes to
two endpoints. The signed log potential calculation in the interlacing
draft makes all nonzero weights available in $\widetilde O(\sqrt N)$
per deletion. Clamp forbidden choices by exact masks and include the
last-box sign. The update reverses from the selected box. This costs
$\widetilde O(k\sqrt N)$ and leaves only the known inner shape to erase.

## 3. Why the pair does not generalize by simply choosing a sign

For $b>2$ the two character sectors occupy just $2/b!$ of the ordered
label space. At $b=3$ the standard representation already gives coupled
channels. Here is a diagnostic for a direct attempt to reduce every
sector to independent scalar Cauchy matrices.

Take $S\subseteq T$, $\gamma=T/S$ of size $b-1$, at one active
crossing. In the [window reference](../../../experiments/window_ports.py)
each vertex is a skew word for $\gamma$ with one of $b$ insertion
positions. Send a removable input through the ordered tokens. At
each collision apply the usual $A$ and at detours keep the letter.
A star can start at any vertex. Write the resulting orthogonal map
as $[\Phi\ C]$, stars first. Equivalently the nonstar inputs are
skew words for $T/(S-p)$ and outputs are words for $(T+q)/S$.
Write $X,Y$ for the diagonal observables of the external contents
$p,q$ on the nonstar inputs and outputs, respectively. Then
$$
 YC-CX=\Phi\Psi,\qquad C^T Y C=X,\qquad \Psi=\Phi^T Y C .
$$
Indeed telescope $q-p$ along every path between collisions.
At the chosen collision the local factor $(x-y)A_{xy}$ becomes
$\alpha_x\beta_y$. The part after that break starts with exactly
the star column $\alpha$. The part before it is the incoming amplitude
contracted against $\beta$ at the vertex, giving the corresponding
row of $\Psi$. Orthogonality gives the other two equalities.
This identity survives coincident contents where division fails.

The [channel probe](../../../experiments/batch_channels.py) also tests a
matrix resolvent. In the star space put $K(z)_{tt}=0$. For positions
zero and one, take the diagonal block on skew words $d$ with entries
$1/(z-c(d_1))$, where $c(d_1)$ is the first box content. Transport
this block to any ordered pair of distinct positions by simultaneous
permutation, moving the star past its neighbor by a swap and using
Young generators for two ordinary neighbors. The tested identity is
$$
 [\Phi^T(z-Y)^{-1}\Phi]^{-1}=f_S(z)^{-1}(I-K(z)).
$$
The following provides a derivation and pinpoints the size obstruction.

* The star action is the induced action on a marked position and a
  skew word. The window intertwines adjacent generators. Away from
  a collision the acted-on pair is unchanged. On a pair meeting the
  live letter, the two-step window is the two-insertion branching
  change in §2, so its two sign subspaces are preserved. For a star
  at either position the same two-step identity exchanges the two
  starts. More explicitly, when the spectator is $d$ and both
  output orders exist, the two star columns in orders $(q,d),(d,q)$
  form the matrix with rows
  $(\alpha_S(q),0)$ and
  $(\alpha_T(q)/(q-d),\alpha_T(q))$ for this local pair.
  The one-box update and Young's two-by-two generator exchange the
  columns. In the forced case $q-d=\pm1$ the remaining row has the
  required sign. This local verification applies with the appropriate
  intermediate shapes. Thus the compressed moments of $Y$ commute
  with the star action.
* Schur complementation in the two column groups gives
  $zI-\Phi^T Y\Phi-\Psi(z-X)^{-1}\Psi^T$ for the left side.
  For star position zero, the diagonal block of $\Phi^T Y\Phi$
  is zero and the block to position one is identity. The first
  follows from the zero mean of the star column. For the second,
  a first emitted $d_1$ arrives at the next position and
  $\alpha_S(d_1)\beta_{S+d_1}(d_1)=1$. Later nonstar propagation
  preserves content matrix elements by $C^T Y C=X$ applied to the
  remaining window. Permutation covariance gives the other blocks.
* In the first star position $\Psi_p$ is $\beta_S(p)$ times the
  projection onto paths beginning with $p$, deleting that letter.
  At position one use the neighboring transposition on that path.
  Consequently $\Psi_p\Psi_p^T$ has first diagonal block
  $\beta_S(p)^2 I$ and first off-diagonal block with entries
  $\beta_S(p)^2/(c(d_1)-p)$. Here $\Psi_p$ denotes all columns
  carrying the specified removable box. Use
  $g(z)=1/f_S(z)=z-\sum_p\beta_S(p)^2/(z-p)$ and $g(c(d_1))=0$.
  Then $g(z)/(z-c)=1+\sum_p\beta_S(p)^2/((z-p)(c-p))$.
  Substitution proves the two representative blocks and hence the
  identity by covariance. All equalities are rational identities
  away from poles, with continuation where appropriate.

Two obstructions are concrete.

1. At $S=(4,2)$, $T=(5,3)$ the skew contents are $4,1$.
   On one row of the standard $S_3$ representation the displacement
   has singular values $\sqrt{10},\sqrt3$. In a basis diagonalizing
   the star corner $A=\Phi^T Y\Phi$ one obtains
   $A=\operatorname{diag}(-1,1)$ and
   $B=\Psi\Psi^T-6I$ with diagonal $(-2,3)$ and off-diagonal
   magnitude $\sqrt6$. To check these numbers, on the symmetric and
   alternating lines the $(A,B)$ eigenvalues are $(2,4),(-2,-6)$
   by contracting the adjacent block $\operatorname{diag}(4,1)$
   with the two skew sign vectors and including the star exchange
   sign. The full traces of $A,B,A^2,B^2,AB$ are $0,0,12,102,30$
   from the six off-diagonal blocks. Subtract the two lines and
   divide by two for a fixed standard row. This gives $A$ eigenvalues
   $\pm1$, $\operatorname{tr}B=1$, $\operatorname{tr}B^2=25$,
   and $\operatorname{tr}(AB)=5$, which determine the entries above.
   In fact $K(z)=((z-5)A+B)/((z-4)(z-1))$
   on that row by interpolating the two possible first contents.
   The matrices $K(z)$ do not commute for distinct regular $z$.
   No single fixed channel basis diagonalizes the family. At
   $S=(1)$, $T=(2,1)$, a same-content block at $p=q=0$ even
   has both singular values $1/2$ despite zero displacement there.
2. More generally $\Psi\Psi^T$ has diagonal blocks $|S|I$ and
   neighboring block $\operatorname{diag}(c(d_1))$ from the same
   partial fractions. In particular $\sum_p\beta_S(p)^2=|S|$ follows
   by expanding $g$ at infinity using the one-box identity.
   All off-diagonal block norms are at most the
   largest absolute skew content. For the staircase $(2b,\ldots,1)$
   add one independent box to each of the first $b-1$ rows.
   The least eigenvalue is at least
   $2b^2+b-(b-1)2b=3b$ by the block row-sum bound. The star
   dimension is $b!$. The displacement therefore has full star rank.
   This excludes uniformly tiny **explicit** displacement rank. It
   does not lower-bound the gates for a structured quantum encoding.

## 4. Recovering all sectors with signed strips

This reduction avoids storing a matrix of all the channels in §3.
Write $N=m+b$ and decompose an ordered injection into its sorted
image subset $I$ and an assignment permutation $h\in S_b$.
Apply the small QFT to $h$, giving $\nu,L,R$ in the real convention
$\sqrt{d_\nu/b!}\,\rho_\nu(h)_{L,R}$.

**Seed.** For each $\nu\vdash b$ let $d$ be its Durfee side. Fill
the first $d$ rows from left to right, then the remaining parts of
the first $d$ columns from top to bottom in column order. This is a
standard tableau $T_0(\nu)$. The contiguous runs are eigenvectors
of the within-run adjacent generators with sign $+$ for rows and
$-$ for columns. There are at most $2d\le2\sqrt b$ runs. Runs may
be subdivided while retaining this property.

**Input.** Save $R$ and a coherent copy of $\nu$, replace the right
index by $T_0$, and inverse-transform the assignment register.
For the product $H$ of the within-run symmetric groups and the
representative $u$ increasing in each run, the coefficient at $uh'$
is proportional to
$\rho_\nu(u)_{L,T_0}\chi_H(h')$ for $h'\in H$.
Split the assignment into $u$ and $h'$. The latter is a known
normalized signed uniform state, so undo its signs and uniform
preparation. The remaining coset coefficient is exactly
$\sqrt{|H|d_\nu/b!}\,\rho_\nu(u)_{L,T_0}$. Process the several sets
of image positions by the streams of §2 in run order. At each run
delete future image positions from the ranks, just as in the
two-digit conversion. Expand the signed right skew vector after each
run in the same gauge. By induction in stages this is the unrestricted
transform on the Fourier input with $R$ replaced by $T_0$. In
particular the old basis shape and intermediate strip endpoints must
be uncomputed from the known right path, not left as branch records.

**Output.** For a fixed outer shape $\Omega$ the skew right tail
carries $\rho_{\Omega/\lambda}$ of $S_b$. Let $J_t$ be orthogonal
copies of $\nu$ therein. No circuit has to determine the embeddings
or the multiplicity index $t$. For sorted representative $g_I$,
Schur orthogonality gives the requested coefficient-state at $\Omega,Q$
as
$$
 \sqrt{\frac{d_\Omega}{d_\lambda\binom Nb d_\nu}}
 \sum_t \langle Q|\rho_\Omega(g_I)|P,J_t L\rangle\,|J_t R\rangle .
$$
This follows by summing the ordered formula against
$\sqrt{d_\nu/b!}\rho_\nu(h)_{L,R}$. The transform with the seed has
exactly the same coefficients and $|J_t T_0\rangle$ in the last
factor. To restore $R$, use the isometry
$$
 E|\psi\rangle=(F_b\otimes I)\frac1{\sqrt{b!}}
       \sum_{g\in S_b}|g\rangle\,\rho_{\Omega/\lambda}(g)|\psi\rangle .
$$
In our convention
$E J_t|j\rangle=d_\nu^{-1/2}\sum_i|\nu,i,j\rangle\,J_t|i\rangle$.
Thus the exposed seed index factors out even on a superposition of
multiplicities. Erase it using the exposed shape, transfer the saved
$R$, erase the saved shape against the exposed one, and apply
$E^\dagger$. This returns the clean group ancilla. There is no
postselection. The dense check uses the equivalent matrix unit
$(d_\nu/b!)\sum_g\rho_\nu(g)_{R,T_0}\rho_{\Omega/\lambda}(g)$.

## 5. What gate bound would suffice?

Besides the signed transforms, a batch pays $O(1)$ small QFTs and
$\widetilde O(b^2)$ gates for the skew action and local conversions.
A fixed adjacent sorting schedule for $g$ supplies the controlled
Young generators on consecutive tail slots, using their two signed
contents. The small QFTs use the same real convention throughout.
There is also $\widetilde O(N)$ per run for position conversion by
sorted joins. Saved endpoints erase by reverse addition from the
appended right contents. The intra-run uniform state can be prepared
with factorial digits and an inversion-parity phase. These operations
fit the stated budgets. For superpositions of shapes use public slot
capacities, conditional masks and a public maximum number of runs.
No loop bound depends on a measurement.

Assume a uniform clean signed-strip transform of cost
$\widetilde O(N+k^c)$ for a fixed $c\ge1$, including coherent control
over $k$ and insertion masks. Split long runs at
$K=\lfloor n^{1/c}\rfloor$ for a full problem of size $n$.
A public schedule must also bound the cost of expanding the right
skew paths on a superposition of different shapes. Give row $i$ and
lower column $i$ separate public capacities $\lfloor b/i\rfloor$
for $1\le i\le\lfloor\sqrt b\rfloor$. Split each capacity into
chunks of size $K$ and a final shorter chunk, using inactive masks.
The sum of capacities is $O(b\log(b+1))$. Thus
$\widetilde O(\sqrt b+b/K)$ calls suffice, with
$\widetilde O(b)$ total padded length.
The additional $\widetilde O(b\sqrt n)$ skew expansion cost fits
within $\widetilde O(n\sqrt b)$ since $b\le n$. Thus, with batch size
$b$ and a final partial batch, the full recurrence is bounded by
$$
 F(n)\le O(n/b)\,F(b)+
 \widetilde O(n^2/\sqrt b+n^2/K+n b).
$$
Here $F(b)$ denotes a uniform upper bound through size $b$.
The coefficient on $F(b)$ includes a constant number of calls per
batch. With $b=\lfloor n^{2/3}\rfloor$ this gives the **conditional**
exponent $\max(5/3,2-1/c)$. There is no need to assume the quadratic
candidate for this implication. Recurse on the strictly smaller
groups down to bounded size. For any proposed exponent $a>1$ the
recursive term has power $1+(2/3)(a-1)<a$. Uniform precision can
be budgeted by splitting the error over the calls with a constant
safety factor per recursion level. The product of the successive
branching factors is polynomial in $n$ by the geometric shrinkage
of the logarithms. An inverse-polynomial local tolerance times the
global tolerance suffices. A fixed sorting-based conversion of the
permutation to insertion digits in near-linear cost is described
in [§14.6](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).

A useful alternative target is $\widetilde O(N k^\gamma)$ for any
$0\le\gamma<1$. For a public row or column run $i\le\sqrt b$ the
length is at most $b/i$, so the sum of the padded costs is
$\widetilde O(N b^{(1+\gamma)/2})$. Choosing
$b\asymp n^{2/(3-\gamma)}$ gives exponent $1+2/(3-\gamma)$.
Neither target is achieved by the present letter-by-letter rule.
In particular substituting $b=2$ into a batch recurrence only saves
a constant number of passes.

## 6. An obstruction for online signed streams

Take $k$ bits $z_i$ and an old prefix staircase with $2k+1$ rows.
Extra first-row padding permits any larger old prefix size. For
$i=0,\ldots,k-1$ add one box in row $2+2i+z_i$ to the emitted
prefix. The chosen boxes are in distinct columns and rows, so this
is valid for either sign. These intermediate states are reachable
by the signed-prefix unitary, allowing input superpositions.

Query bit $i$ by presenting the next old box in row $2+2i$ with
content $p$. If $z_i=1$, the box is missing and the detour emits
content $p$ with certainty. If $z_i=0$, the box is already present.
The active block has no addable output of content $p$. For this
staircase the designated rows below the first have addable contents
spaced by two. Adding any subset removes those chosen contents and
can only create neighbors of opposite parity. Thus the emitted **content**
decodes the bit perfectly. Row alone need not do so.

Suppose the state just before the query is any encoding of the past
independent of the next query. Take the fixed bounded-arity circuit
for one online step, with no free indexed memory, and require an
explicit output content before the next query. The previously stored
qubits touched by this step, together with any untouched output wires,
form a quantum random access code for $k$ bits. At output trace
distance $\delta<1/2$ they must number at least
$(1-H_2(\delta))k$ by [Nayak's bound](https://arxiv.org/abs/quant-ph/9904093).
This costs $\Omega(k)$ gates when $k\gg\log N$. One can use the same
fixed old endpoint for all queries by later adding the unqueried test
boxes and padding the first row. The staircase and this suffix fit
at a constant fraction of the stages when $k^2$ is sufficiently small
relative to $N$. For a worst-case fixed schedule implementing each
prefix transition to the stated accuracy, the costs then sum to
$\Omega(Nk)$. The hard prefixes can differ at different stages.

This bound assumes the prefix promise at each step. It does **not**
cover advance joint processing of queries and the previous state,
delayed output, a different intermediate representation with no
per-step decoding requirement, or a circuit specified only by its
final action. In particular it does not rule out the targets in §5.
It does rule out attaining them throughout the relevant range just
by giving this online emitter a more clever cache.

## 7. Reproduction and next calculation

Run the four test files in the configured environment.

    .venv/bin/python -m pytest -q tests/test_pair_induction.py tests/test_pieri_stream.py tests/test_batch_channels.py tests/test_strip_lift.py

* [Ordered pairs](../../../experiments/pair_induction.py) compares ordinary
  induction twice, direct matrix coefficients, the signed sweep,
  and the right-generator action.
* [One-pass signed induction](../../../experiments/pieri_stream.py) reconstructs
  every ordered pair over all 30 starting partitions through target
  $S_8$ (5,760 columns). The largest entry discrepancy against two
  sequential inductions was below $2.8\times10^{-16}$. Direct checks
  of both signs for three and four insertions through the same target
  cover 3,822 and 1,752 signed columns, respectively. The largest
  discrepancy was below $4\times10^{-16}$. The tests also exercise
  both outcomes of the online membership query.
* [Channel checks](../../../experiments/batch_channels.py) cover the displacement,
  compressed resolvent, three-insertion witnesses, and independent-box
  families. [All-sector lifting](../../../experiments/strip_lift.py) checks
  every subset, input path and irrep for $2\le b\le4$ through target
  $S_6$, plus every $S_5$ irrep at one five-insertion subset. It
  compares the intermediate seed and the restored columns separately.

These are dense numerical references, not a compiled circuit. The
next calculation, begun below, is a **window of old letters inside one signed strip**.
Fix the old endpoint on the right and the emitted endpoint on the left
of the window. They are invariant while its letters transform. Try
to share the large interlacing transform across the window, treating
interactions between its changing poles and zeros explicitly. This is
the analogue of [recursive time cuts](time-cuts.md) that avoids
the one-query-at-a-time premise of §6.

## 8. First old-letter window calculation

There is a useful exact factorization on separated horizontal windows.
Let $R$ be the original prefix at the end, $S$ the emitted prefix at
the start. Assume $S/R$ is horizontal. Use only old letters, no
detours, and distinct incoming rows and distinct outgoing rows whose
boundary edits do not collide or cancel. In particular each selected
old content $y_i$ is a surviving zero of the frozen filtered resolvent
for $(R,S)$ and each emitted $x_i$ a surviving pole. Require the
individual shifts below to preserve the strictly interlacing lists.
Write $A_0$ for the frozen matrix.

At step $i$ the unprocessed old boxes shift zeros $y_j\to y_j-1$
for $j>i$. The already emitted boxes shift poles $x_j\to x_j+1$
for $j<i$. Taking the corresponding residue and reciprocal derivative
ratios in §2 gives the path amplitude
$$
 \prod_i A_0(x_i,y_i)
 \prod_{i<j}
 \sqrt{\frac{x_j-x_i}{x_j-x_i-1}
       \frac{y_i-y_j}{y_i-y_j+1}}\,
 \left(1+\frac1{x_i-y_j}\right).
$$
In particular the mixed factor appears twice under square roots,
once in the earlier row weight and once in the later column weight.
The two square-root ratios depend separately on input and output.
The remaining factor links an earlier **output** to a later **input**.
This entry formula alone is not a unitary factorization. The separate
weights need not be contractions.

Even for two old letters this mixed kernel can have robust full rank.
Take $R_i=8(r-i+1)$ and $S_i=R_i+3$ for $1\le i\le r$. Then on
the first $r$ rows the kernel is $H_{ij}=1+1/(9(j-i)+4)$.
The all-ones part is positive semidefinite. The symmetric part of
the Cauchy term has diagonal $1/4$ and off-diagonal entries
$4/(16-81(j-i)^2)$. Its least eigenvalue is at least
$1/4-8\pi^2/(65\cdot6)>0.047$ by the absolute row-sum bound.
Hence $\sigma_{\min}(H)>0.047$. One may reserve an additional row
on each side for the other two letters so all these variable pairs
obey the distinctness assumptions. This concerns the raw mixed
factor only. It is not a bound on the rank of a physical error or
on the cost of a circuit.

There is still structure after changing basis. For a pole $q$ define
$D_q$ to have star entry zero and diagonal $1/(q-y)$ on old columns.
For $x\ne q$, partial fractions and orthogonality give
$$
 (A_0 D_q A_0^T)_{xz} =
 \frac{\delta_{xz}-(\alpha_x/\alpha_q)\delta_{qz}}{q-x}.
$$
Indeed split $1/((x-y)(q-y))$ into a difference divided by $q-x$.
The missing star contributions in the two row inner products cancel.
Thus in this basis the off-diagonal correction is supported on one
row and column. The next issue is to implement those couplings
coherently when the marked coordinate itself is a previous output,
including cases where a zero and pole cancel and the dimension changes.

[The separated-window probe](../../../experiments/strip_window.py) compares
the factorization against the actual letter stream for lengths one
through four. Omitting the mixed factor fails already at length two.
The companion tests also check the singular-value bound through
$r=128$ and the conjugation identity at all 13 output poles of a
12-row example. Run them with

    .venv/bin/python -m pytest -q tests/test_strip_window.py
