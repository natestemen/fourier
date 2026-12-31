# Exact data transfer from the Young transform

An exact Young transform gives two tensors for checking whether two
tables are inverse permutations. One weights a valid pair by the sign
of the permutation. That sign lets a determinant enforce many data
transfers at once.

We adapt the grid and two inverse checks of
[Shuyang Xu, *Reciprocal pairs and superlinear Boolean circuit lower
bounds*, §§3–4](https://nextrxiv.org/papers/NR-2026.3304).
Xu works over fixed finite fields and converts a determinant into a
permanent there. Here the sign tensor supplies the determinant directly.
We choose an integral basis with determinant one and implement integer
entries by sums of signs. We use no finite-field volume lower bound.

## Statement and parameters

All logs are base two, and $[h]=\{0,\ldots,h-1\}$. Use binary
one-line inputs for $S_n$, and two separately stored Young indices
whose swap costs $O(n\log n)$ gates. Assume a unitary circuit with
$G(n)$ arbitrary two-qubit gates, arbitrary one-qubit gates and clean
ancillas implements the [manuscript transform](../hexagon/main.tex)
**exactly** on the legal inputs, with zero final work.

For $n\ge 2^{359}$ let $s\ge6$ be largest with $2^{60s-1}\le n$.
Put
$$
 B=2^{30s},\qquad r=30s-1,\qquad m=2^r=B/2,\qquad
 N=Bm=2m^2,\qquad p=129\lfloor(r-1)/129\rfloor .
$$
Thus $N\le n<2^{60}N$, $r-129\le p\le r-1$ and $p\ge129$.
In particular $p=\Theta(\log n)$, $m^2=\Theta(n)$ and
$2\le m/2^p\le 2^{129}$.

Consider the functions in Definitions 7.6 and 7.7 of
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf).

* $\mathrm{Lookup}_{p,r+p}(f,a)=\prod_i f(a_i)$, for $2^{r+p}$
  addresses of $p$ bits each and a common table of $2^p$ signed
  entries. A pair of bits $(b_0,b_1)$ represents $b_0(-1)^{b_1}$.
* $\mathrm{Translate}_{p,S}(h,x,y)$ tests
  $y(u,z\oplus h)=x(u,z)$ for all $u\in[S]$ and $z\in\{0,1\}^p$,
  where $S=mp2^{r-p}$ and $h$ has $p$ bits.

**Exact tensor bound.** For each function $D$ above there is a
binary-index tensor network $T_D$ of size $O(G(n)+n\log n)$, bounded
arity and local entries of absolute value at most one, such that
$$
                    D=(n!)^{q_D} T_D .
$$
Here $q_D$ is the number of payload fields below, at most 180. The
external factor has logarithm $O(n\log n)$. Equivalently, absorb
it into $O(n\log n)$ scalar factors of magnitude at most two by
successively extracting powers of two. Each factor $c\in[1,2]$
can itself be represented with a summed binary index carrying
weights $1,c-1$, so even the scaled network can have entries bounded
by one. The charged data sizes are
$$
 A_{\rm look}=p2^{r+p},\qquad A_{\rm trans}=S2^p=pm^2 .
$$
Both are $\Theta(n\log n)$. The construction is nonuniform.
The [batch simulation](young-batch.md) addresses conversion from
complex tensors to signed Boolean sums.

## 1. Two inverse tensors without a promise on the tables

Let $U$ be the circuit and $F$ the ideal isometry on legal inputs.
Use the trivial and sign irreducible labels $\tau_0,\tau_1$, each
with its unique pair of tableaux and all work zero. Since each label
is in the image of $F$, exactness gives
$$
 U^\dagger|\tau_e\rangle
 =\frac{1}{\sqrt{n!}}\sum_{g\in S_n}\operatorname{sgn}(g)^e
                       |g,0\rangle,\qquad e=0,1 .
$$
Copy the one-line basis bits to fresh zero wires by CNOTs. On the
original register apply $U^\dagger S_{\rm tab} U$, where $S_{\rm tab}$
swaps the tableaux. Reality and orthogonality imply
$S_{\rm tab} F|g\rangle=F|g^{-1}\rangle$. The two registers now
have coefficient tensor
$$
 (n!)^{-1/2} I_e(A,C),\qquad
 I_e(A,C)=
 \begin{cases}
    \operatorname{sgn}(A)^e & A\text{ a permutation and }C=A^{-1},\\
    0 &\text{otherwise}.
 \end{cases}
$$
Both tables are external indices. In particular the tensor vanishes
on all malformed tables even though the circuit specification says
nothing about its action on an illegal input.

To check tables on $[N]$, fix the last $n-N$ positions in both
tables to the identity. Convert the remaining values from zero-based
to one-based indexing before using the tensor. Padding preserves sign
and the normalization is still $1/\sqrt{n!}$.

Each tensor costs $O(G(n)+n\log n)$. Merge one-qubit gates on
each wire between successive two-qubit gates. Work wires meeting
no two-qubit gates and starting and ending at zero can be contracted
into a single scalar of modulus at most one. The copy, index
conversion, pins and tableau swap cost $O(n\log n)$.

## 2. An integral grid with a determinant independent of the data

Write $\Delta=1/2048$, $a=\lceil\Delta s\rceil$ and
$b_0=\lfloor s/2\rfloor$. We construct $B$ rows of length $B$,
with $m$ active rows. Each active row $b$ has alternatives $R_b(x)$
indexed by $b_0$ data bits. We need three properties.

1. Distinct alternatives of the same row have disjoint supports.
2. Every simultaneous choice of alternatives has determinant one.
3. Given a fixed row, a variable column and the data, its entry is
   a sum of signs of circuit size $O(s)$, and support membership
   costs $O(s)$ with a unique valid auxiliary assignment.

### Binary labels

Use a binary linear code of length $s$, dimension at least $b_0$ and
distance at least $a$ with $O(s)$ check incidences. For completeness,
take $v=\lfloor s/2\rfloor$ checks and choose six independent checks
with replacement for each coordinate, counting repeated incidences
in the parity. A nonzero kernel vector of weight $h<a$ touches at most
$3h$ checks. As $v\ge s/3$ and $3h\le v$, a union bound at weight $h$
is at most
$$
 \binom{s}{h}\binom{v}{3h}(3h/v)^{6h}
 \le \bigl(e^4\,9^3(h/s)^2\bigr)^h .
$$
Here $e$ is the base of natural logarithms. Summing over $h\ge1$
with $h/s<\Delta$ gives less than one by the geometric bound.
Fix a successful check matrix. Its kernel has dimension at least
$s-v$. On an information set, meaning coordinates giving a bijective
projection of the kernel to a binary cube, pin the data followed by
zeros. Guessing and checking the codeword $z(x)$ then has exactly one
valid extension and costs $O(s)$.

### A basis of determinant one

Put $L=2^{15}$, $U_0=[L]^2$ and $E=\mathbb R^{U_0}$. Index rows
and columns by $U_0^s$ in the same order. In one factor order the
interior points (both coordinates positive) first, then the nonzero
axis points, then the origin. Take the following basis rows in that
order.

* Use unit vectors for the interior points.
* At $(0,y)$ with $y>0$ use the horizontal line indicator, and at
  $(x,0)$ with $x>0$ the vertical line indicator.
* At $(0,0)$ use the horizontal line indicator.

The basis matrix is lower triangular with diagonal one. Its last
$2L-1$ rows span the space $J$ of horizontal and vertical line
indicators, since the sum of the horizontal lines equals the sum of
the vertical lines.

In the tensor power basis, let $W$ be the span of rows with at least
$a$ line factors. Equivalently, $W$ is the sum over sets of $a$
coordinates of the spaces requiring a factor in $J$ at those
coordinates and allowing all of $E$ elsewhere. Hence
$$
 \dim W\le B\binom{s}{a}(2/L)^a
          \le B(2e/(L\Delta))^a < B/2 .
$$
Keep these basis rows as fixed fillers. Replace all remaining rows by
the corresponding unit rows $e_b$. The matrix is still triangular
with diagonal one in the induced lexicographic order. Select $m$ of
the unit rows as active, with index set $\mathcal B$. All other rows
are fixed. A simultaneous reordering of rows and columns to ordinary
binary order preserves the determinant.

### Active rows and signs

For $b\in\mathcal B$ and data $x$, at each coordinate $\nu$ let
$l_\nu$ be the indicator of the horizontal or vertical line through
$b_\nu$ according to $z(x)_\nu$, and put $P_\nu=e_{b_\nu}-l_\nu$.
In the expansion of $e_b=\bigotimes_\nu(P_\nu+l_\nu)$ keep only terms
with fewer than $a$ line factors,
$$
 R_b(x)=
 \sum_{\substack{I\subseteq\{1,\ldots,s\}\\|I|<a}}
 \bigotimes_{\nu=1}^{s}
 \begin{cases}
     l_\nu & \nu\in I,\\
     P_\nu & \nu\notin I .
 \end{cases}
$$
The discarded terms belong to $W$. Adding combinations of the fixed
filler rows to active rows preserves the determinant exactly.

To evaluate a column $k$, check that every $k_\nu$ lies on the
chosen line. Let $c$ count coordinates with $k_\nu=b_\nu$. Every
such center must be in $I$. Off the chosen lines or for $c\ge a$
the entry vanishes. Otherwise it equals
$$
 \sum_{j=c}^{a-1}(-1)^{s-j}\binom{s-c}{j-c}
   =(-1)^{s+a-1}\binom{s-c-1}{a-c-1}\ne0 ,
$$
by Pascal's identity. The support test is therefore just the line
tests and $c<a$. Different codewords differ on at least $a$ lines,
and at every difference a common column would have to use the
center. This proves disjointness.

For the entry itself guess the $s$ membership bits of $I$, check
the line and center conditions and $|I|<a$, and contribute
$(-1)^{s-|I|}$ on success, zero otherwise. Summing these terms
realizes the full integer with local factors of magnitude at most one.
Counting bits costs $O(s)$ with a balanced tree of binary adders,
since level $j$ costs $O(js/2^j)$ after padding to a power of two.
The fixed rows need only local line or point tests.

## 3. Checking tagged permutations

For each active $b$ take a map $f_b:[m]\to[m]$ and payload fields
$x_{b,i},y_{b,j}$ of $b_0$ bits. The desired product predicate says
that every $f_b$ is a permutation and $y_{b,f_b(i)}=x_{b,i}$.
On filler rows take $f_b$ to be the identity.

Use the same physical index order $(b,i)$ on each table, with the
grid name first and the $r$-bit record index last. Form a tensor by
the following sums and local tests.

1. At each $(b,i)$ guess a column $k$ and write
   $A(b,i)=(k,f_b(i))$. Multiply by the entry $R_b(x_{b,i})_k$
   or the fixed filler entry. Guess $C$ and use the unsigned
   tensor $I_0(A,C)$.
2. At each $(k,j)$, if $C(k,j)=(b,i)$ set $H(k,j)=(b,j)$.
   This is a local copy of part of $C$ and the current index.
   Guess $Q$ and use the signed tensor $I_1(H,Q)$.
3. At each active $(b,j)$ check that the grid name in $Q(b,j)$
   belongs to the support of $R_b(y_{b,j})$. Only the source
   contributes a signed row entry.

When both inverse checks succeed,
$$
    H A(b,i)=(b,f_b(i)),\qquad Q(b,f_b(i))=A(b,i).
$$
The composite is bijective, so each $f_b$ is a permutation. The
support tests then force the requested equalities. Conversely, for
a true predicate, each $j$ receives exactly one record from each
grid row. To make $A$ bijective choose a bijection $\pi_j:b\mapsto k$
independently for each $j$. Both $C$ and $Q$ are forced. On the
slice with last index $j$, $H$ acts by $\pi_j^{-1}$, so
$$
              \operatorname{sgn}(H)=\prod_j\operatorname{sgn}(\pi_j).
$$
This is why the sign belongs on the **second** inverse check.
For each $j$ the sum of the weighted terms is the determinant of
the corresponding matrix of rows, exactly one. Thus the product
predicate is realized with no multiplicity factor.

Each field costs two inverse tensors and $O(N\log N)$ further
bounded-arity tensors. The fixed choices of rows, code and fillers
are used at fixed table locations. No variable lookup into their
descriptions is needed. For an $h$-bit payload, split into
$q=\lceil h/b_0\rceil$ fields with zero padding, sharing the same
$f_b$ and multiplying the checks. The normalized circuit tensors
from §1 give the predicate times $(n!)^{-q}$.

## 4. A batch of look-ups

Divide the $2^{r+p}$ queries into $m$ groups of $2^p$ queries, one
group per active row. Give each group the following $m$ records.

* The first $2^p$ are the table entries, in key order.
* The next $2^p$ have the query addresses as keys.
* Any remaining slots hold padding records.

Each record stores a padding bit, a $p$-bit key, its original
$r$-bit slot and the two table bits. For queries use zero table
bits. Padding uses key and table bits zero. The payload length is
$h=r+p+3\le 60s$, so $q_D=\lceil h/b_0\rceil\le180$.

Guess the destination permutation and the sorted array in every
group. Apply §3 to the entire records. Require adjacent records in
the guessed array to be strictly increasing in lexicographic order
of padding bit, key and original slot, with nonpadding first.
The slot breaks all ties, so the sorted array and the destination
permutation are unique. For each key its table record precedes
all its queries. Scan the sorted array from left to right carrying
the latest table value. Recognize record types by original slot,
multiply that value into the result at each query, and ignore
padding. This gives exactly the specified signed product, including
when a queried value is zero. Comparisons, the scan and copying the
common table use $O(m^2r)$ additional gates.

## 5. Translations

Index records in each active row by $(v,z)$ with $r-p$ and $p$
bits respectively. Use
$$
                   f_b(v,z)=(v,z\oplus h)
$$
and put a $p$-bit payload at each position. Its bit positions,
together with $b,v$, give $S=mp2^{r-p}$ strings of length $2^p$.
Take the source and destination payloads from $x$ and $y$ under
this fixed indexing. Section 3 with $q_D=\lceil p/b_0\rceil$ tests
precisely $\mathrm{Translate}_{p,S}$. The labels and fan-out of
$h$ cost $O(m^2r)$.

## 6. Interface for repeated copies

All the local classical checks above can be written as bounded-arity
truth tables, with equality tensors for fan-out and a sum over each
guessed bit. Deterministic gate outputs are uniquely determined.
This accounts for the size and entry bounds in the statement.

For $2^d$ copies, identifying the table inputs of the look-up
tensors or the offset inputs of the translation tensors gives,
respectively,
$$
        \mathrm{Lookup}_{p,r+p+d},\qquad
        \mathrm{Translate}_{p,2^dS}.
$$
The other inputs are disjoint. The charged data size is $2^d A_D$.
One may first simulate independent copies and then identify the
common inputs, since restriction preserves a pointwise error bound.

Exactness enters in §1. Constant error in the prepared state does
not guarantee exponentially accurate entries after the external
normalization, and this construction alone gives no such extension.
