# Four horizontal margins in linear many row operations

Return to the original [four-sided counterexample](merge-diagrams.md).
Both high alphabets need repair at once. The two repairs interact,
but a single comparison at each row suffices to describe the
interaction. This also works when the strip lengths differ.

Let $A=(r^p)$, $H_s=A+(s)$, and take
$$
 \begin{array}{cc|c}
     a & b & H_s\\
     c & d & H_t\\ \hline
     H_l & H_w & T
 \end{array}
 \qquad s+t=l+w,\qquad m=2pr+s+t.
$$
Each incoming copy is unique by Pieri and duality. We give the
signed [classical crossed permutation](merge-six.md) and its
inverse, with both *output* copies, using
$$
                       \boxed{\widetilde O(p)}
$$
bounded-arity gates on compact row lengths and cut profiles.
The hidden logarithms are in $m+1$. Even enormous strips need
no expansion. This result concerns the classical part of the
factorization. A fast circuit for all the quantum rotations
and the ordinary crossed map in these coordinates is open.

## 1. Two scans and a shared correction

Use $p$ parts throughout. Write $D(b)_i=r-b_{p+1-i}$. Compute
$g$ from $e=D(b)$ and $h$ from $e=D(c)$ by the same scan.
For $g$, start $z_{p+1}=0$ and work downwards from $p$ to $1$:
$$
 q_i=a_i+d_i-e_i+z_{i+1},\qquad
 z_i=(q_i-e_{i-1})_+\ (i>1),\qquad z_1=0,\qquad g_i=q_i-z_i.
                                                               \tag{1}
$$
Here and below $x_+=\max(0,x)$. Both $a/e$ and $d/e$ are
horizontal strips, allowing the common determinant translation
if $e_p<0$. This is the [shared-capacity calculation](merge-strip.md)
with just one companion row. It gives horizontal $g/a$ and $g/d$
of sizes $w$ and $s$. Similarly $h/a$ and $h/d$ have sizes
$t$ and $l$. Define
$$
 M_i=\max(g_i,h_i),\qquad L_i=\min(g_i,h_i)-a_i,\qquad
 C_i=\begin{cases}
        \min(L_i,d_i-M_{i+1}) & i<p,\\
        L_p & i=p,
     \end{cases}
 \qquad E_i=L_i-C_i,\qquad E_0=0 .
$$
All these numbers are nonnegative. The answer is
$$
 \boxed{T_i=r+M_i+E_{i-1},\qquad
        T_{2p+1-i}=r-d_i+C_i\quad (1\le i\le p).}              \tag{2}
$$
The extra $L_i$ common to the two repairs goes into the reflected
row up to capacity $d_i-M_{i+1}$. The remainder goes into the
next upper row. At $i=p$ the two destinations coincide.

For instance, with $p=2,r=1$ and all four lengths two, take
$a=d=(1)$, $b=c=(2,1)$. Both repaired profiles have
$g=h=(3,0)$. Sending the whole overlap to the next upper row
would give $(4,3,1)$, a perfectly legal partition with the wrong
shape. Here $L_1=2$ and $C_1=E_1=1$. Equation (2) gives
$(4,2,1,1)$, agreeing with the [explicit permutation](merge-third.md#3-an-arbitrary-number-of-boxes-from-a-single-row).

### Both output indices

Fix row-reading tableaux on all four margins. Use the profiles
$$
     X_u^g=E_u+\sum_{i>u}(g_i-d_i),\qquad
     X_u^h=E_u+\sum_{i>u}(h_i-d_i),\qquad 0\le u\le p.           \tag{3}
$$
Here $X^g$ is the recording copy and $X^h$ the insertion copy.
They start at $s,l$ respectively and end at zero. To see the
meaning of $X_u^g$, cut after the first position child and the
first $u$ letter groups of its second child. At $u=0$ the
shape is $H_s$. At $1\le u\le p$ read the shape as follows.

* Its first $u$ rows are those of $T$. If $u<p$, the next
  length is $r+X_u^g$ and the rest through row $p$ have length $r$.
* Rows $p+2,\ldots,p+u$ are the last $u-1$ parts of $T$ in
  order, padding $T$ to $2p$. Rows past $p+u$ are empty.
* Row $p+1$ is fixed by the size $pr+s+ru+t$.

Each successive difference is a horizontal strip, standardized
in increasing column order. The insertion copy uses $X^h$ and
the same rule with $l,w$ in place of $s,t$. This defines each
index from its own two child shapes and $T$. The circuit keeps
only the profiles. The [sign](merge-six.md) is $(-1)$ raised
to $N(T)+N(a)+N(b)+N(c)+N(d)$ since the four $N(H_s)$-type
terms are identical.

### Inverting the rule

Write $U_i=T_i-r$, $V_i=r-T_{2p+1-i}$, $G_i=X^g_{i-1}-X^g_i$
and $K_i=X^h_{i-1}-X^h_i$. The spill can be read directly:
$$
 E_i=(U_{i+1}-V_i)_+\quad(i<p),\qquad E_p=E_0=0.
$$
Indeed $U_{i+1}-V_i=M_{i+1}+L_i-d_i$. Taking maxima and
minima of the profile differences gives
$$
 \begin{aligned}
 d_i&=U_i-\max(G_i,K_i)-E_i,\\
 a_i&=V_i+\min(G_i,K_i)-E_{i-1},\\
 g_i&=G_i+d_i+E_i-E_{i-1},\qquad
 h_i=K_i+d_i+E_i-E_{i-1}.
 \end{aligned}
$$
Finally undo (1) from $i=1$ upwards with $z_1=0$. Put
$b_i^*=a_i+d_i-g_i-z_i$. For $i<p$ take
$z_{i+1}=(g_{i+1}-b_i^*)_+$, and retain $z_{p+1}=0$.
Then $e_i=b_i^*+z_{i+1}$. This works because $g_{i+1}\le e_i$
with equality whenever $z_{i+1}>0$. Take $b=D(e)$ and repeat
with $h$ for $c$. The formulas require a constant number of
linear scans on logarithmic words, with no data-dependent
array searches. Compute, copy and reverse each direction to
erase the input coherently.

## 2. Realizing the two corrected boundaries

Let $Z(u,v)$ be the shape after the first position and value
children and $u,v$ groups of the second children respectively.
At the origin take $a$. The top and left boundaries are
$$
 \begin{aligned}
 Z(0,v)&=\left(r+\sum_{i=1}^v(g_i-d_i),r^{v-1},g_{v+1},\ldots,g_p\right),\\
 Z(u,0)&=\left(r+\sum_{i=1}^u(h_i-d_i),r^{u-1},h_{u+1},\ldots,h_p\right)
 \end{aligned}                                                   \tag{4}
$$
for positive cuts. Keep the triangular southeast matrix with
entries $d_{u+v-1}-d_{u+v}$ and zero-extend all parts.

Apply the [high-letter repair](merge-strip.md#3-repairing-the-right-margin-in-the-actual-rsk-square)
on each axis. The proof for $g$ uses only that $a/e,d/e$ are
horizontal and $e_1\le r$. In particular it needs neither
$a\supseteq d$ nor $d_1\le r$. The original top companion is
the single row of weight $a-e$. The original first high strip
has size $r-e_1$ and the later bare parts $a_{i+1}$ are at
most $e_i\le r$. Thus the boundary exists even for overhangs.
The repair gives (4) since the final companion has one row
of weight $g-d$. Highest $d$ follows the repaired $b$ to
produce highest $H_w$. Transpose the same construction for
$c$ and $H_t$. The two constructions use distinct legs of each
corner, with both tableaux of $d$ highest. The [four-mask
assembly](merge-diagrams.md#2-the-two-independent-boundary-chains)
therefore realizes both simultaneously. All incoming copies
are unique and the external carriers are spectators.

## 3. Exact solution of the growth rule

Put $F_i=M_i+L_{i-1}$, extending $M,L,d$ by zeros, including
$L_0=0$. In particular $F_{p+1}=L_p$. For $1\le u<v$ set
$$
 X(u,v)=\sum_{j=u+1}^v(g_j-d_j)+E_u,\qquad
 J(u,v)=\sum_{j=u+1}^v(F_j-g_j)-E_u .
$$
Set $J(u,u)=0$. For $1\le u\le v$ the complete answer, with
$i=u+v+1-k$, is
$$
 Z_k(u,v)=
 \begin{cases}
 r+M_k+E_{k-1}-d_i & k\le u,\\
 r+[k=u+1]X(u,v)& u<k\le v,\\
 F_k+[i>0]\,(r-d_i)+[k=v+1]J(u,v)
                 +[k>v+1,\ i>0]C_i & k>v .
 \end{cases}                                                     \tag{5}
$$
In the last line use $C_i=0$ outside $1,\ldots,p$.
Transpose and exchange $g,h$ for $u>v$. The final diagonal
gives (2), including $F_{p+1}=C_p$. The final two edges give
exactly (3) and the stated profile decoding.

### The two comparisons

We check the [Fomin rule](merge-seam.md#1-boundary-data-and-answer).
It takes the larger neighbor in row $k$, then adds the smaller
neighbor minus the northwest predecessor from row $k-1$. At
$k=1$ add the matrix entry instead. Useful inequalities are
$$
 g_i,h_i\le F_i\le\min(g_{i-1},h_{i-1})\quad(2\le i\le p+1),
 \qquad  M_i\le d_{i-1}\quad(2\le i\le p).
$$
The first upper bound uses $M_i\le a_{i-1}$. Consequently for
$u<v$,
$$
 \begin{aligned}
 C_u\le J(u,v)&\le d_u-g_v,\\
 X(u,v)&\le M_{u+1}+E_u-d_v .
 \end{aligned}                                                   \tag{6}
$$
In fact $J(u,u+1)=\min(F_{u+1},d_u)-g_{u+1}$, and its later
increments lie between zero and $g_{v-1}-g_v$. For $X$ use
$g_v-d_v\le d_{v-1}-d_v$ at each later step.

### Off the diagonal

Write $N,W,B$ for north, west and northwest at $u<v$.
For $k<u$ the neighbors agree. At row $u$ the west length
$r+M_u+E_{u-1}-d_v$ dominates north by (6) with $u-1$
in place of $u$. For $u=1$ use
$\sum_{j\le v}(g_j-d_j)\le g_1-d_v$ directly. The first
$u$ rows telescope the $d$ differences, starting with the
matrix entry. The carry into row $u+1$ is $N_u-B_u=g_v-d_v$.

For $u+1<v$, the west length at $u+1$ is $r+X(u,v-1)$,
and north is $r$. The subsequent middle rows stay $r$.
At row $v$ west is $r+F_v-d_u+J(u,v-1)\le r$ by (6)
and $F_v\le g_{v-1}$. If $v=u+1$, row $v$ instead has
west $r+F_v-d_u$ and north $r$. Its positive excess is $E_u$.
This proves the middle line of (5) in both cases. In particular
the minimum at $v$ is $W_v-[v=u+1]E_u$.

At $v+1$ north dominates. For $u>1$ the two corrections
above $r+F_{v+1}-d_{u-1}$ are $J(u-1,v)$ and $C_{u-1}$.
Adding the carry from $v$ gives the required correction because
$$
 J(u-1,v)-J(u-1,v-1)+J(u,v-1)-[v=u+1]E_u=J(u,v).
$$
For $u=1$ west $F_{v+1}$ dominates north $g_{v+1}$ instead.
Subtract $B_v=g_v$ in the carry, giving the same answer by
$J(1,v)=J(1,v-1)+F_v-g_v-[v=2]E_1$.

For $k\ge v+2$ and $u>1$ the neighbors agree. The preceding
minimum is west, and its difference from northwest replaces
the term with index $i-1$ by the one with index $i$ in
$[i>0]\,(r-d_i+C_i)$, with $F_{k-1}$ canceling. For $u=1$
west $F_k$ wins and the preceding minimum equals northwest.

### On the diagonal

At $(1,1)$ the maximum takes $M$ with $r-d_1$ added to
row one. The minimum minus $a$ gives $L$ with the same addition
to row one. Shift this minimum difference by one row and add
the matrix entry $d_1-d_2$ to obtain (5).

For $u=v=j>1$ the neighbors agree through row $j-1$.
At $j$ the two parts above $r$ are $g_j-d_j+E_{j-1}$ and
$h_j-d_j+E_{j-1}$. The maximum and the carry $d_j-d_{j+1}$
give the first line of (5). At $j+1$ the two corrections
to $r+F_{j+1}-d_{j-1}$ are
$$
        F_j-E_{j-1}-g_j,\qquad F_j-E_{j-1}-h_j .
$$
Their maximum cancels against the corresponding part of the
minimum at $j$ after subtracting $B_j=r+F_j-d_{j-1}$. The
result is $r+F_{j+1}-d_j$. Their minimum is $C_{j-1}$, so
the same telescoping as in the tail above handles $j+2$
and beyond. This finishes the induction.

The [reference](../../../experiments/merge_four.py) implements
the scans and separately reconstructs the permutation from ordinary
Pieri copies. The [tests](../../../tests/test_merge_four.py) check
both full output tableaux, the inverse and the vertex formula.
