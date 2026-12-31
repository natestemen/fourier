# A horizontal strip through the diagonal of the growth diagram

This is the growth calculation for a repaired third margin.
It starts **after** the change of the top boundary. The key point is
that the new and old boundaries meet at $a$, even though extending
the new top formula back to the origin would give $\gamma$.

Use the [two-diagram conventions](merge-diagrams.md) with
$A=(r^p)$ and margins
$$
 \begin{array}{cc|c}
 a & b & S=A+\theta\\
 c & d & A\\ \hline
 R=A+\eta & A+(f) & T .
 \end{array}
$$
Let $c=D(d)=(r-d_p,\ldots,r-d_1)$ and $d\subseteq A$.
Pad all partitions in the following calculation with zeros.
Assume
$$
 d\subseteq a\subseteq\gamma,\qquad
 \gamma_i\ge a_i\ge\gamma_{i+1},\qquad
 X_i=\gamma_i-a_i,\qquad \sum_i X_i=f .
$$
Let $B'$ be the companion of an LR filling of $\gamma/d$ of
content $\theta$, and $L$ the companion of an LR filling of
$a/d$ of content $\eta$. All have at most $p$ rows. As in the
[boundary construction](merge-diagrams.md#2-the-two-independent-boundary-chains),
write $B'_{\le v}$ and $L_{\le u}$ for shapes of subtableaux.

## 1. Boundary data and answer

Write $u,v$ for the positive position and value groups included.
Take $Z(0,0)=a$ and for $1\le v,u\le p$ set
$$
 \begin{aligned}
 Z(0,v)&=(r+(B'_{\le v})_1,\ldots,r+(B'_{\le v})_v,
                                      \gamma_{v+1},\ldots,\gamma_p),\\
 Z(u,0)&=(r+(L_{\le u})_1,\ldots,r+(L_{\le u})_u,
                                               a_{u+1},\ldots,a_p).
 \end{aligned}                                                    \tag{1}
$$
The changed first step $a\to Z(0,1)$ is horizontal. The first
part is at least $\gamma_1$ by the usual boundary argument,
and every lower part $\gamma_{j+1}$ is at most $a_j$.
Fill the square with the [matrix growth rule](merge-crystal.md#2-a-representative-integer-matrix).
With $N,W,J$ the north, west and northwest neighbors, the entries are
$$
 \begin{aligned}
 Z_1&=\max(N_1,W_1)+d_{u+v-1}-d_{u+v},\\
 Z_{h+1}&=\max(N_{h+1},W_{h+1})+\min(N_h,W_h)-J_h.
 \end{aligned}                                                    \tag{2}
$$
All edges remain horizontal, since $J_h$ lies between
$\max(N_{h+1},W_{h+1})$ and $\min(N_h,W_h)$.

**Claim.** The entire upper triangle $1\le v\le p$, $0\le u\le v$
agrees with the [two-diagram formula (4)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal)
with $\gamma$ in place of $a$ and top companion $B'$. In particular
$$
 \boxed{T=Z(p,p)=(r+\gamma_1,\ldots,r+\gamma_p,c).}                \tag{3}
$$
The edge $v=p$ is independent of the left companion. Explicitly,
if $\sigma[s,t]$ denotes the insertion shape of the bottom-up
row word of $B'$ restricted to $[s,t]$, the upper formula is
$$
 Z_h(u,v)=
 \begin{cases}
 \gamma_h & h>u+v,\\
 r+\sigma[u+1,v]_{h-u} & u<h\le v,\\
 r+\gamma_h-d_{u+v+1-h} & \text{otherwise}.
 \end{cases}                                                     \tag{4}
$$
Only the diagonal needs a correction argument. At $0<u<v$ all
three predecessors are already in this triangle with positive
second coordinate, so the original growth proof applies directly.

## 2. What must be carried below the diagonal

For a fixed $v\ge1$ and $u\ge v$, use nonnegative integers $D^v_u$
with $D^v_v=0$. They are unrelated to the complement operation
$D(d)$. The lower formula is
$$
 Z_h(u,v)=
 \begin{cases}
 \gamma_h & h>u+v,\\
 r+M^v_{h-v}(u) & v<h\le u,\\
 r+\gamma_h-d_{u+v+1-h}+[h=u+1]D^v_u & \text{otherwise}.
 \end{cases}                                                     \tag{5}
$$
Only row $u+1$ outside the middle band carries a correction.
The empty chain starts with $M^v(v)=0$. We prove the two
invariants
$$
 0\le D^v_u-D^v_{u-1}\le X_u,\qquad
 M^v\text{ is an LR companion on rows }v+1,\ldots,p
 \text{ with inner parts }d_u
 \text{ and outer parts }
 \gamma_u-D^v_u+D^v_{u-1}.                                      \tag{6}
$$
The bounds and the outer parts in (6) are for $u>v$.
The letter labels in this companion retain their original
numbers $v+1,\ldots,p$. For the base column take
$M^0(u)=L_{\le u}$ and $D^0_u=\sum_{t\le u} X_t$.
These satisfy (6), since the outer parts are $a_u$.
At $v=0$ use (1) itself outside the middle band.

Advance one column $v$ at a time, from $1$ through $p$.
In each column the upper part follows from (4) and the
preceding column, and we check the diagonal before advancing
downward. Abbreviate
$$
 M(u)=M^{v-1}(u),\quad H(u)=M^v(u),\quad
 E_u=D^{v-1}_u,\quad F_u=D^v_u,\quad
 n_{h,u}=M_h(u)-M_h(u-1).
$$
In particular $E_{v-1}=0$.

### The diagonal

For $u=v>1$, the north neighbor has (4). The west neighbor
has (5) for the previous column. Their only differences are
$$
                     W-N=-E_v e_v+E_v e_{v+1}.
$$
Indeed the single middle part in the west uses
$M_1(v)=\gamma_v-d_v-E_v$, and the north uses exactly
$\gamma_v-d_v$ there. By (6), $E_v\ge0$. Relative to the
common unperturbed neighbor, the maximum adds $E_v$ in row
$v+1$, while the minimum in row $v$ loses exactly $E_v$.
The northwest predecessor has no correction by the preceding
diagonal case. The two changes in (2) cancel.

At $u=v=1$ the north is $(r+\gamma_1-d_1,\gamma_2,\ldots)$,
the west is $(r+a_1-d_1,a_2,\ldots)$ and $J=a$. The maximum
is north and $\min(N,W)-J=(r-d_1)e_1$. This gives (4)
directly. Thus $F_v=0$ in both cases.

### Rows outside the middle band for $u>v$

Put $s=u-v$. The first part of the west middle band obeys
$$
          M_1(u)\le \gamma_v-E_v-d_u\le\gamma_v-d_u
$$
by the [interval width bound (6)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal)
on the preceding companion, restricted to its rows $v,\ldots,u$.
Hence at row $v$ the north length $r+\gamma_v-d_u$ wins
the maximum. All earlier rows agree across the two neighbors.
The carries of (2) replace $-d_{u+v-h}$ by $-d_{u+v+1-h}$
through row $v$, starting with the explicit matrix entry.

At row $u$ the two lengths after subtracting $r$ are
$$
          b_N=\gamma_u-d_v+F_{u-1},\qquad b_W=M_{s+1}(u).
$$
At row $u+1$ the west neighbor for $v>1$ exceeds north by
$E_u$, while $J_u$ carries $E_{u-1}$. Substitution in (2)
therefore gives the required outer part in (5) with
$$
 F_u=E_u-E_{u-1}+\min(b_N,b_W)-\gamma_u+d_v.                    \tag{7}
$$
For $v=1$ the maximum in row $u+1$ is instead $\gamma_{u+1}$
against $a_{u+1}$, and $J_u=a_u$. Formula (7) gives the
same answer because $E_u-E_{u-1}=\gamma_u-a_u$ in this case.
In higher numbered rows the minimum at $u+1$ uses the uncorrected
length for $v>1$, and the rest of the carries are unchanged.
For $v=1$ the west parts there equal the corresponding parts of
$J$, so every further carry vanishes.

### Why the correction stays nonnegative

Put $Q_u=d_v-d_u-\sum_{h\le u-v}n_{h,u}$, with $Q_v=0$.
Since $M_{s+1}(u)$ counts only letters $u$, its value is
the total weight $\gamma_u-d_u-E_u+E_{u-1}$ minus
$\sum_{h\le s}n_{h,u}$. Thus (7) becomes
$$
                  F_u=\min\{F_{u-1}+E_u-E_{u-1},\ Q_u\}.        \tag{8}
$$
The difference
$$
 Q_u-Q_{u-1}=d_{u-1}-d_u+
             \sum_{h<s} n_{h,u-1}-\sum_{h\le s}n_{h,u}
$$
is a [skew column slack (3)](merge-diagrams.md#2-the-two-independent-boundary-chains)
of the preceding companion. It is nonnegative. Since $F_v=Q_v=0$
and $E$ is nondecreasing, (8) implies by induction
$$
     0\le F_u-F_{u-1}\le E_u-E_{u-1}\le X_u,\qquad
     P_u:=E_u-E_{u-1}-F_u+F_{u-1}=(b_N-b_W)_+ .                 \tag{9}
$$
This justifies each use of a nonnegative correction on the way
down the column.

### Checking the next companion

For $1\le h\le s$ set
$$
 C_h(u)=(M_{h+1}(u)-H_h(u-1))_+,\qquad C_0(u)=0.
$$
The middle part of (2) is
$$
 n'_{h,u}:=H_h(u)-H_h(u-1)
   = n_{h,u}+C_h(u)-C_{h-1}(u)+[h=s]P_u.                       \tag{10}
$$
The initial minimum uses $M_1(u)$ by the width bound above.
The last maximum normally contributes $M_{s+1}(u)$ over
$H_s(u-1)=0$ and here gains $P_u$. The intervening comparisons
give the two consecutive $C$ terms.

The chain is nonnegative and interlacing. Indeed $H_h(u)$
dominates $M_{h+1}(u)$ by the west edge. For $h<s$ it dominates
$H_h(u-1)$ by the north edge, with the same inequality immediate
at $h=s$. For $h>1$ that edge also gives $H_{h-1}(u-1)\ge H_h(u)$.
These are the horizontal strip conditions. Summing (10) and
using $C_s(u)=M_{s+1}(u)$ yields the letter weight
$\gamma_u-d_u-E_u+E_{u-1}+P_u=\gamma_u-d_u-F_u+F_{u-1}$.

To check the remaining skew column conditions, take $v<u<p$,
and write
$$
       J_{h,u}=d_u-d_{u+1}+\sum_{t<h} n_{t,u}
                             -\sum_{t\le h} n_{t,u+1}\ge0
$$
for the old slacks. For $1\le h\le s$ the new slack is
$J_{h,u}+C_{h-1}(u)-C_h(u+1)$, since neither sum includes a
$P$ term. From (10),
$$
          H_h(u)\ge M_{h+1}(u)+n_{h,u}-C_{h-1}(u).
$$
It follows that $C_h(u+1)$ is at most
$(n_{h+1,u+1}-n_{h,u}+C_{h-1}(u))_+$.
Since $J_{h+1,u}\ge0$, the difference of the two $n$ terms is
at most $J_{h,u}$, proving nonnegativity.
For $h\ge s+1$ both sums use all of the respective new weights.
The new slack is then the difference of the two consecutive
outer parts in (6). It is at least $a_u-\gamma_{u+1}\ge0$
by (9) and the horizontal strip hypothesis.

The two sets of conditions give an LR companion. To recover the
filling, put $n'_{h,u}$ letters $h$ in row $u$, in sorted order,
starting after part $d_u$. The slacks give column strictness and
the interlacings give the lattice reading condition. This closes
the induction and proves (3) and (4).

The lower chain and the full square are proof devices. Evaluating
the total from $\gamma$ and $d$ takes a single scan of $p$ parts.
Computing an output multiplicity label in another convention
requires its own algorithm.
