# The full two-row mixed-spin transform with one carry bit

Take even $m$ and any ordinary $\lambda=(u,v)$, $u+v=m$, $u\ge v\ge0$.
Use the [redundant shifted convention](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
There is a **unitary**, with a clean inverse, intertwining
$$
 [\lambda]\otimes\overline A_m\ \longrightarrow\
      V_{(u,v)}\ \oplus\ V_{(u+1,v-1)}
$$
in $\widetilde O(m)$ gates. Omit invalid strict shapes and drop
a trailing zero. In particular at $\lambda=(q,q)$ this gives the
entire first mixed basis change $B_R$ of
[the two-map reduction](mixed-spin.md#1-the-two-maps), independent
of any staircase or terminal exchange assumption. It goes beyond
the [first use of the swap](two-row-swap.md). The
[higher-row construction](higher-carry.md) extends the first
converter. The second mixed basis change remains open in general.

We work in the basic difference convention
$v_i=(\gamma_{i+1}-\gamma_i)/\sqrt2$. The
[explicit lift conversion](mixed-spin.md#4-a-quasilinear-circuit-for-any-disjoint-matching)
from $\overline A_m$ to this convention is simultaneous on all
generators. It uses one choice of axis signs and a quarter turn by
spin parity. In the proof all Clifford axes belong to the full
$m$-axis spin, including during an odd-size prefix.

## 1. The local gate

Read the ordinary tableau as a string of row bits, top $0$ and
bottom $1$. Start after label one with shifted shape $(1,0)$ and
carry zero. At size $k$ the old shifted shape $(a,b)$, $a>b\ge0$,
and carry $r\in\{0,1\}$ represent ordinary shape $(a-r,b+r)$.
Write
$$
 n=k+1,\qquad D=a-b,\qquad h=\sqrt{ab/k},\qquad
 X=\gamma_1,\quad Z=\gamma_n,\quad Y=\gamma_d
$$
where $d$ labels the first box of the shifted bottom row.
Terms involving $Y$ have zero coefficient before that box exists.
An incoming ordinary bit $i$ and carry $r$ give $u=r+i$.
Output shifted bit $t$ and carry $s$ with $t+s=u$.
The spin block is
$$
 F_{ts,ri}=C_t B_{s,r} R_r .
$$
The first rotation is
$$
 R_r=\frac{(1+\sqrt{k/n})I+(-1)^r XZ/\sqrt n}{\sqrt{2+2\sqrt{k/n}}}.
$$
When $u=0$ or $2$ the middle operation is identity. When $u=1$,
in increasing carry order on both sides, use
$$
 B=\begin{pmatrix} c&L\\ L&c\end{pmatrix},\qquad
 c=\sqrt{k/n}\sqrt{1-D^{-2}},\qquad
 L=\frac{X}{\sqrt k}\left(Z+\frac{2\sqrt{ab/n}}D Y\right).
$$
At $D=1$ only $r=0$ and $s=1$ are legal in this case, so use
the single block $L$. Indeed $L^\dagger=-L$ and
$L^2=-(1-c^2)I$ using $k^2-D^2=4ab$. The middle operation is
unitary on every legal input sector. For $u=2$ one needs $D\ge3$.
These cases exhaust the legal input and output paths.

For the new shifted content $x=a$ if $t=0$, $x=b$ if $t=1$, set
$$
 C_t=\frac{(1+\ell)I+f ZY}{\sqrt{2+2\ell}},
 \qquad \ell=\sqrt{\frac{nx}{k(x+1)}},\qquad
 f=(-1)^t\sqrt{\frac{k-x}{k(x+1)}} .
$$
At $x=0$ take $C_t=I$ and make $Z$ the new second diagonal axis.
This is the only special case for a new diagonal. Both $R_r$ and
$C_t$ are real Clifford rotations. After the final step the carry
is determined by the final shape and conversely.

## 2. A recursion for checking the gate

The proof below works with matrices of order at most three over
the real Clifford algebra on $X,Y,Z$. It avoids choosing phases of
large intertwiners by diagonalization.

Write $S_{ij}$ for the **ordinary** Young transposition on the
input tableau and put
$$
 Q_n=\sum_{\ell<n}\gamma_\ell S_{\ell n},\qquad
 J_n=\sum_{\ell<n} S_{\ell n},\qquad
 \sqrt2\,L_n=\gamma_n J_n-Q_n.
$$
Here $L_n$ is the shifted JM operator of the input generators
$v_i S_{i,i+1}$. This follows from $L_1=0$ and the
[shifted JM recurrence](mixed-spin.md#2-a-prefix-compatible-shifted-convention),
since conjugation by $v_i$ negates the exchanged axes. For
$S=S_{n,n+1}$ we have the ordinary transposition identity
$$
 Q_{n+1}= Z S+S Q_n S .                                      \tag{1}
$$

**Induction invariant.** Just before step $n$, conjugate operators
by the previous gates. The unnormalized sum $\sum_{j=1}^k\gamma_j$
is $(-1)^r\sqrt k X$. The operator $Q_n$ preserves the shifted
prefix, and its block for $u=r+i$ is
$$
\begin{aligned}
 Q_0&= aX/\sqrt k-hY,\\
 Q_1&=\begin{pmatrix}
 (b-1)X/\sqrt k+(D+2)hY/D&\sqrt k\,g_D X\\
 \sqrt k\,g_D X&-(a-1)X/\sqrt k-(D-2)hY/D
 \end{pmatrix},\\
 Q_2&=-bX/\sqrt k+hY,\qquad g_j=\sqrt{1-j^{-2}}.
\end{aligned}                                                \tag{2}
$$
Here subscripts $0,1,2$ name **blocks** of $Q_n$. Omit illegal
indices throughout. The initial case $k=1$ is $Q_n=\gamma_1 S_{12}$
with ordinary signs $+1,-1$. The rotation $R_r$ takes
$(-1)^r\sqrt k X+Z$ to $(-1)^r\sqrt n X$ and the off-diagonal
$L$ flips $X$, proving the uniform-sum update.

We give the local matrix checks for (2). Define
$$
 X_r=\sqrt{k/n}X-(-1)^r Z/\sqrt n,\qquad
 Z_r=\sqrt{k/n}Z+(-1)^r X/\sqrt n .
$$
Putting hats on (2) means replacing $X$ on the diagonal by $X_r$
and keeping the off-diagonal unchanged. This is conjugation by
the first rotations because $R_r X R_{1-r}^\dagger=X$.
The ordinary $J_n$ entry $j_{ri}$ is $a-r$ for $i=0$ and
$b+r-1$ for $i=1$. With $x_t$ as in §1,
$$
 B\left[\operatorname{diag}(j_{ri} Z_r)-\widehat Q_u\right]
  =\operatorname{diag}\!\left(
       x_t\sqrt{n/k}\,Z+(-1)^t hY
    \right) B .                                              \tag{3}
$$
For example at $u=1$ the two diagonal entries in brackets are
$(b-1)\sqrt{n/k}\,Z-(D+2)hY/D$ and
$(a-1)\sqrt{n/k}\,Z+(D-2)hY/D$. The off-diagonal is
$-\sqrt k\,g_D X$. The diagonal correction from multiplying by
$B$ is $-\sqrt k\,g_D LX=c(\sqrt{n/k}\,Z+2hY/D)$.
The off-diagonal identity follows by anticommuting $X$ through
$Y,Z$ and using $YZ=-ZY$. At $D=1$ just the component from
$r=0$ to $s=1$ is used. The final rotation sends the displayed
output vector to $\sqrt{x_t(x_t+1)}Z$, including the zero vector
at birth. This proves the correct shifted JM diagonal.

For completeness, the following block multiplication verifies the
propagation of (2) by (1). Let $Q^+$ be (2) for $(a+1,b)$ and
$Q^-$ for $(a,b+1)$, **before** the final rotation on the output.
In these expressions use $k'=n$, $D'=D\pm1$, and replace the
new product $h'Y'$ respectively by
$$
 hY-bZ/\sqrt{nk},\qquad hY+aZ/\sqrt{nk}.                     \tag{4}
$$
These are $C_t^\dagger h'Y' C_t$. For $b=0,t=1$ the latter
expression equals $\sqrt{a/n}\,Z$ as required.

Order incoming triples $(r,i,j)$ lexicographically with $j$ the
next ordinary row bit. Put
$T_d=\left(\begin{smallmatrix}-1/d&g_d\\g_d&1/d\end{smallmatrix}\right)$
and $[A,B']_{13,2}$ for the block $A$ on slots $1,3$ and scalar
block $B'$ on slot $2$. Write $\mathcal Z=\operatorname{diag}(Z_r)$.
The four products are
$$
\begin{array}{c|c|c|c|c|c}
 r+i+j&S&\widehat Q&\mathcal B&\mathcal Z&
  \mathcal B(\mathcal Z S+S\widehat Q S)\mathcal B^\dagger\\ \hline
 0&1&\widehat Q_0&1&Z_0&Q^+_0\\
 1&T_{D+1}\oplus1&\widehat Q_0\oplus\widehat Q_1&
  1\oplus B&(Z_0,Z_0,Z_1)&[Q^+_1,Q^-_0]_{13,2}\\
 2&1\oplus T_{D-1}&\widehat Q_1\oplus\widehat Q_2&
  B\oplus1&(Z_0,Z_1,Z_1)&[Q^-_1,Q^+_2]_{13,2}\\
 3&1&\widehat Q_2&1&Z_1&Q^-_2
\end{array}                                                   \tag{5}
$$
The middle columns use only the two-by-two Young rule and (2).
For a direct way to check the two larger products, write $N$
for the corresponding last column and multiply on the right by
$\mathcal B S$. The identity to check is
$$
 N\mathcal B S=\mathcal B\mathcal Z+\mathcal B S\widehat Q.
$$
For example in row one of the weight-one case put
$e=g_{D+1},f=1/(D+1)$. Writing $U,V,W$ for the $11,12,22$
entries of $Q^+_1$ gives
$$
 -f U+ e V L= Z_0-f\widehat Q_0,\quad
 e U+f V L=e(\widehat Q_1)_{11},\quad
 V c=e\sqrt k\,g_D X .
$$
The products use $XL=(Z+2\sqrt{ab/n}\,Y/D)/\sqrt k=-LX$.
In both rows of (5) of size three, expansion in $X,Y,Z,XY,XZ,YZ$
uses $4ab=k^2-D^2$ and $g_{D\pm1}^2=D(D\pm2)/(D\pm1)^2$.
At $D=1$ omit the third input and the second output in the
weight-one case. At $D=2$ omit the third input and third output
in the weight-two case. Weights two and three require respectively
$D\ge2$ and $D\ge4$. Applying the final rotations to (5) proves
the invariant at the next step.

An [exact polynomial check](../../../tests/test_two_row_recurrence.py)
expands (3) and (5), using the shorter product above. It keeps
integer coefficients on Clifford monomials and half-integral
powers of $a,b,k,n,D-2,D-1,D,D+1,D+2$. Within each class of
fractional exponents, clear a common Laurent monomial and put
$a=b+D$. All remaining factors are affine in $b,D$. If the
largest total degree is $d$, the test verifies vanishing on a
$(d+1)$ by $(d+1)$ integer grid by exact arithmetic, which proves
the polynomial identity. No independence assumption on radicals
is needed. The products extend to $b=0$ and the retained boundary
channels by continuity, omitting slots as described above.

## 3. Checking the adjacent generator, including its sign

Every subsequent gate commutes with the shifted action on the
completed prefix. Indeed $X,Y$ anticommute with the earlier
shifted generators, as does the fresh axis. The gate uses only
even products. For a diagonal axis whose label may change under
a swap, the off-diagonal difference lift carries the axis to
minus its new label. The controls depend only on the prefix shape,
carry and incoming letter. This observation also shows that
later gates preserve all previously obtained shifted JM operators.

The first generator is $t_1=L_2$, fixed by the first step.
For $n\ge2$ it remains to check $t$, the image of $v_n S$ under two consecutive
steps $n,n+1$. It preserves the old shifted path and the final
ordinary shape. By (1)–(5) the two JM operators on these steps are
the required $\sqrt{x(x+1)/2}\,\gamma_n$ and
$\sqrt{y(y+1)/2}\,\gamma_{n+1}$. The identities
$t L_n+L_{n+1}t=t L_{n+1}+L_n t=I$ follow from the defining
recurrence. Thus $t$ preserves the unordered pair of squared
JM eigenvalues and can only connect the two orders of the same
cells. In each diagonal block the two linear identities force
the shifted seminormal diagonal. For example, multiplying the
first identity on the right by $L_n$ and the second on the left
by $L_{n+1}$ and subtracting gives the formula for distinct
squared values. The two contents are always distinct.

In a legal off-diagonal block, the identities require $t$ to
negate and exchange the corresponding nonzero axes. Also it
anticommutes with $X$ by the uniform-sum invariant and the
unchanged outgoing carry. Multiply this block by the plain
difference lift $v_n$. The result is an even real Clifford
element commuting with $X$ and all nonzero axes of the two new
cells. Of the axes available to the two steps, at most one
remains, either the old second diagonal or a new one. An even
Clifford monomial commuting with a given axis omits it. Thus
the result is scalar. Since $t$ is an involution, the block
is $\pm\sqrt{1-(q_x+q_y)/(q_x-q_y)^2}\,v_n$, where
$q_x=x(x+1)/2$.

The sign is positive. In this two-step computation keep $b$
fixed and increase $D\ge2$ continuously, with $a=b+D$.
The block computations (1)–(5) are identities in these real
parameters. In particular the local recurrence still holds:
$J_{n+1}=S+S J_n S$ follows directly from $T_{D\pm1}$ and
the two ordinary contents, and $v_n$ negates and interchanges
the last two axes. The off-diagonal magnitude never vanishes
for these two incomparable cells. At $D=2$ the omitted channel
is decoupled in the limit, since $g_{D-1}=0$ and the corresponding
carry block has zero diagonal. For $D\to\infty$, $R$ and $B$
tend to identity and the Young exchange tends to the bare
switch of the two paths. The top-row $C$ tends to identity.
The lower-row $C$ has the same limiting coefficients in either
order, and $v_n$ transports its two axes with cancelling signs.
At diagonal birth this last rotation is absent. The limiting
off-diagonal is therefore $+v_n$. This fixes the sign everywhere
and proves intertwining of every adjacent generator.

## 4. Gate implementation

Store a running top and bottom count and a single carry. Keep
$u$ transiently, perform the spin rotation and carry mixing, write
$t=u-s$, and clear $u$ from the two output bits. The rotation
$B$ is a single plane rotation controlled in the eigenbasis of
the carry bit flip. Conjugate the normalized linear combination
of $Y,Z$ to one axis first. At $D=1$ implement the deterministic
carry transition and its spin block. The other rotations also
use a bounded number of plane rotations each. The last counts
can be cleared from the final shape. If the input shape is
coherent, keep it or identify it by the final shifted shape
and carry.

To avoid random access to the second diagonal, reserve a spare
spin qubit. On the step that emits the first lower box, park its
Majorana in a spare axis by a signed exchange sending the selected
axis to the spare one. This step is conditioned on the emitted
bit and the preceding count. Later gates touch that spare axis
in place of $Y$. After the stream, scan the shifted output to
undo the exchange at its unique location. This restores the
qubit even in superposition. All exchanges and rotations between
known indices cost logarithmically many gates using a binary
tree of occupation parities. The numerical parameters use only
square roots, ratios and angles of $O(\log m)$-bit counts with
inverse-polynomial nonzero magnitudes. Reversible arithmetic,
rotation synthesis and cleanup with error $O(\epsilon/m)$ per
step therefore give $\widetilde O(m)$ gates. A gate hybrid
controls arbitrary coherent inputs. The adjoint uses the reversed
circuit.

The [reference](../../../experiments/two_row_converter.py) and
[tests](../../../tests/test_two_row_converter.py) check all
adjacent generators on complete carriers through size eight and
the local equations on large row lengths and small row gaps.
