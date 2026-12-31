# Clifford+T lower bounds for the full Young transform

The [support bound](modular-lower.tex) counts every gate that can
enlarge computational support. Here even giving away **every Clifford
gate** leaves a large lower bound. The argument uses the action of
the transform on *both* Young indices and tolerates constant error.

## Statement

Use the [manuscript convention](../hexagon/main.tex)
$$
 F|g\rangle=\sum_{\lambda\vdash n}\sqrt{d_\lambda/n!}
   \sum_{P,Q\in\mathrm{SYT}(\lambda)}
   \rho_\lambda(g)_{P,Q}|\lambda,P,Q\rangle .
$$
Encode the two legal bases by arbitrary injective binary strings.
Include fixed clean bits so the physical unitary $U$ acts on $W$
qubits. Require $\|(U-F)|_{\rm legal}\|_{\rm op}\le\delta\le1/4$,
including all workspace. This covers the full range $\delta=\epsilon/2$
in the manuscript. There are no intermediate measurements or free
resource states. Connectivity and the number of clean ancillas are
unrestricted. All logarithms are base two.

Let $r$ be the affine dimension over $\mathbb F_2$ of the legal output
strings. Equivalently $r$ is the dimension of the span of all XORs
of two such strings. In particular $r\ge\lceil\log(n!)\rceil$.

**Theorem.** Write $\ell=\lceil\log(n!)\rceil$. Let $s$ be the
dimension of the space of XOR masks translating the legal output
set onto itself. Then $s\le\nu_2(n!)$, the exponent of two in $n!$.
The number $t$ of $T$ or $T^\dagger$ gates in any Clifford+T
implementation satisfies
$$
                t\ \ge\ r+\ell-s-1 .
$$
With one-line inputs using the same
binary encoding of values in each slot, the bound is $r+\ell-s$ for
$n\ge3$. With separate tableau coordinates in ordinary binary, $s=0$
for $n\ge3$. Independently, in the elementary library of Hadamards
and gates that conjugate diagonal Paulis to diagonal Paulis, at least
$r$ Hadamards are necessary. This includes the usual
$H,S,\mathrm{CNOT},T$ library and inverses.

For two tableaux with separate binary row and column fields,
$$
 r\ \ge\ 4\sum_{j=5}^{n-1}
     \left\lceil\log\left\lfloor (j-1)/2\right\rfloor\right\rceil
   =4n\log n-O(n).
$$
With just two row words the factor four becomes two. For the
manuscript's binary one-line inputs and two lists of box coordinates,
write $N=n\lceil\log(n+1)\rceil$. Combining the two counts with
the [two-qubit gate bound](young-flow.md) gives at least
$(14-o(1))N$ elementary gates in the $H,S,\mathrm{CNOT},T$ library.
The three counts are disjoint in this library. For arbitrary input
and output encodings, $H$ and $T$ alone cost at least
$3\ell-\nu_2(n!)-1$ in total.

**Finite example.** At $n=10{,}000$ the manuscript encoding has
$N=140{,}000$. The sum for $r$ gives $454{,}316$ and $\ell=118{,}459$,
so at least $572{,}775$ T gates are needed. In the
[finite two-qubit inequality](young-flow.md#adding-disjoint-gate-counts)
the cutoff $m_0=715$ gives $V=494{,}520$, $M=80{,}000$ and
$K'=55{,}710$. Thus $G\ge462{,}373$ and the combined elementary
count is at least $462{,}373+454{,}316+572{,}775=1{,}489{,}464$.

The propagation argument is related to [Jiang and Wang's unitary
stabilizer nullity](https://arxiv.org/abs/2103.09999). We first follow
output $Z$ parities, then all Paulis in §5. The main point is a
uniform gap on the legal subspace. It applies to any extension of
an approximate isometry,
even when the legal inputs occupy a small part of the physical space.

## 1. A test for diagonal operators

Identify the group basis with the orthonormal basis of
$\mathbb C[S_n]$. Write $\tau$ for the identity coefficient, equivalently
the normalized regular trace. For $2\le k\le n$ put $m=k-1$ and
$$
 J_k=\sum_{a<k}(a\,k),\qquad D_k=\operatorname{sgn}(J_k),
 \qquad \operatorname{sgn}(0)=0 .
$$
The sign is spectral calculus on a self-adjoint element with finite
spectrum, hence a polynomial in $J_k$. In particular $D_k$ lies in
$\mathbb C[S_k]$, has operator norm at most one, and is invariant
under conjugation by $S_{k-1}$. By [Jucys–Murphy
diagonalization](../../../lean/Fourier/Murphy.lean), left and right
multiplication $L_k,R_k$ by $D_k$ are both diagonal after $F$. The
eigenvalues are the signs of the contents of $k$ in $P$ and $Q$
respectively. Thus every output sign operator $Z$ diagonal on legal
labels pulls back to $A=F^\dagger Z F$ commuting with both $L_k$
and $R_k$.

The coefficients of $D_k$ on the $m$ star transpositions $(a\,k)$
all equal $\gamma=\tau(|J_k|)/m$ by symmetry and
$J_kD_k=|J_k|$. They carry squared mass
$$
 m\gamma^2\ \ge\ \frac{m}{2m-1}>\frac12 .                         \tag{1}
$$
Indeed $\tau(J_k^2)=m$ and $\tau(J_k^4)=m^2+m(m-1)$, since $J_k^2$
has identity coefficient $m$ and $m(m-1)$ distinct three-cycles of
coefficient one. Hölder gives
$\tau(J_k^2)^3\le\tau(|J_k|)^2\tau(J_k^4)$.

**No nonconstant input sign survives.** Suppose a diagonal sign
$B|g\rangle=f(g)|g\rangle$ satisfies $\|A-B\|\le2\delta$.
If $f$ is nonconstant, take the least $k$ for which it varies on some
$gS_k$. Within this coset it is constant on each smaller coset of
$S_{k-1}$, so it depends only on the value in slot $k$. Choose a
representative $g$ with a minority sign, allowing a tie. The permutations
$g(a\,k)$ visit all other smaller cosets. At least $m/2$ have the
opposite sign. By (1),
$$
 \|[B,R_k]|g\rangle\|^2
     \ge 4(m/2)\gamma^2>1 .
$$
But $\|[B,R_k]\|\le2\|B-A\|\le4\delta\le1$. Hence $B$ is constant.
Then $Z$ must also be constant on the output code, since $F$ is
onto that code and opposite signs are distance two apart.

## 2. Output parities that become input Paulis

Let $Z=Z(q)$ be any physical output parity for which
$V=U^\dagger Z U$ is a signed Pauli. On legal inputs,
$$
                  \|(V-A)|_{\rm legal}\|\le2\delta.              \tag{2}
$$
In fact $ZF=FA$ on these inputs, so compare $ZU$ with $UA$.
The physical Pauli changes computational strings by one fixed XOR
mask. It must preserve the legal input set, since an invalid basis
vector has distance $\sqrt 2$ from a unit vector in that subspace.

**At most two translations.** Write $V|e\rangle=\zeta|h\rangle$
with $|\zeta|=1$. Since $L_k|e\rangle=R_k|e\rangle$ and $A$
commutes with both operators, (2) implies
$$
            \|(L_k-R_k)|h\rangle\|\le4\delta\le1 .
$$
If $h$ is neither the identity nor $(1\,2)$, choose the least $k\ge2$
with $h([k])\ne[k]$. For $k\ge3$ one has $h(k)\notin[k]$ and
$k\notin h([k])$. The coefficient vectors of $D_k$ and $hD_kh^{-1}$
therefore vanish on each other's star transpositions, by their
respective subgroup supports. For $k=2$ the two single transpositions
are distinct and the same conclusion holds. Right multiplying the
difference by $h^{-1}$ in the group basis gives
$$
 \|(L_k-R_k)|h\rangle\|^2
    =\|D_k-hD_kh^{-1}\|_{2,\tau}^2
    \ge 2m\gamma^2>1,
$$
where $\|x\|_{2,\tau}^2=\tau(x^\dagger x)$. This contradiction leaves
at most two images of $e$, hence at most two masks.

In one-line encoding each slot mask must permute the value alphabet.
If the induced permutations at two slots differed, some common output
value would have distinct preimages there. An input with those two
values would produce a collision. Thus every slot uses the same
permutation. A nonzero common XOR mask fixes no value, whereas
$(1\,2)$ fixes a value for $n\ge3$. Only the zero mask remains.

## 3. Counting gates

Propagate the $W$-dimensional binary space of output $Z$ parities
backwards through the circuit. Clifford gates map Paulis linearly
modulo phases. At a $T$ or $T^\dagger$, keep only the Paulis with
zero $X$ component on its wire. They commute with the gate, and
this costs at most one dimension. With $t$ such gates we retain a
subspace of dimension at least $W-t$ that becomes signed Paulis.
The map to their XOR masks is linear. Its kernel has dimension at
least $W-t-1$, or $W-t$ for one-line inputs with $n\ge3$.

For a kernel element the input Pauli is diagonal. By (2) and §1 the
output parity is constant on legal labels. These parities form the
orthogonal complement of the span of output differences and have
dimension $W-r$. This already gives $t\ge r-1$, or $t\ge r$ for
one-line inputs with $n\ge3$. In particular, any space of output
parities becoming input Paulis has dimension at most $W-r+1$, or
$W-r$ in the one-line case.

For the Hadamard count instead propagate only diagonal Paulis.
At each Hadamard impose zero $Z$ component on that wire. All other
gates in the stated library preserve diagonal Paulis. Thus $W-h$
dimensions or more remain diagonal after $h$ Hadamards, giving
$W-h\le W-r$. This count does not charge a Hadamard hidden inside a
free general Clifford.

## 4. Affine dimension of tableau coordinates

Fix $5\le j<n$. For any
$\lceil(j+1)/2\rceil\le a\le j-1$ take the $(j-1)$-box diagram
with $j-a$ double rows followed by $2a-j-1$ single rows. Its width
is two and height is $a-1$. Both $(a,1)$ and $(1,3)$ are addable,
in either order. Fill the diagram, insert these boxes at $j,j+1$
in the two orders, and complete identically up to $n$. Keep the other
tableau fixed across the pair. The resulting XOR of legal labels is
supported at $j,j+1$ in just one tableau, with identical differences
at the two slots. Shape fields cancel.

XOR each of these differences with the one for a fixed $a_0$.
Column fields cancel, leaving the row encoding of $a$ XOR that of
$a_0$ at both slots. There are $\lfloor(j-1)/2\rfloor$ distinct
vectors, including zero. Their rank is at least the ceiling of the
logarithm of that number. Transpose the diagrams for columns and
repeat in the other tableau. These four spaces are disjoint in
coordinates. Across different $j$, the earliest slot in any nonzero
combination proves independence, since a vector at $j$ has its
two slot values equal. Summing gives the claimed bound, using
$\log(n!)=n\log n-O(n)$. For row-only encodings retain the two row
spaces.

## 5. Counting all Pauli masks

The extra $\ell-s$ comes from ruling out *partial* translations.
An output Pauli that becomes an input Pauli must send either all
legal output strings or none of them into the legal output set.
This statement uses the clean isometry guarantee only on legal
inputs.

### Comparing the two legal sets

Let $\mathcal I,\mathcal O$ be the spans of the legal computational
inputs and outputs, including fixed workspace bits. Suppose $P$ is
an output Pauli and $Q=U^\dagger P U$ is a Pauli. Let $A$ consist of
the legal inputs that $Q$ takes to legal inputs up to phase, and let
$B$ consist of the legal outputs that $P$ takes to legal outputs up
to phase. Complements $A^c,B^c$ are relative to the respective legal
sets. Write $\Pi$ with a subscript for the corresponding orthogonal
projector. The following estimates hold separately for each unit
vector $x$ supported on $A$ and each unit vector $y$ supported on
$A^c$.
$$
       \|\Pi_{B^c}Fx\|\le 2\delta,\qquad
       \|\Pi_B Fy\|\le 2\delta .                              \tag{3}
$$
Indeed $PUx=UQx$ is within $\delta$ of $FQx\in\mathcal O$, so
$PFx$ is within $2\delta$ of $\mathcal O$. Conversely $PUy=UQy$
is perpendicular to $U\mathcal I$, since $Q$ sends each basis
element of $A^c$ outside $\mathcal I$. Every unit vector in
$\mathcal O$ has the form $Fv$ for a unit $v\in\mathcal I$.
Its overlap in magnitude with $PUy$ is at most
$\|(F-U)v\|\le\delta$, by orthogonality to $Uv$. Thus
$\|\Pi_{\mathcal O}PFy\|\le2\delta$. Since $P$ is a permutation
of basis strings up to phases, these two distances give (3).

Let $D$ be any unitary on $\mathcal I$ diagonal in the Young basis.
Splitting the inner product across $B,B^c$ in that basis gives
$$
 |\langle y,Dx\rangle|
 \le a\sqrt{1-b^2}+b\sqrt{1-a^2}\le\sqrt3/2,                 \tag{4}
$$
where $a=\|\Pi_{B^c}Fx\|$, $b=\|\Pi_B Fy\|$. The middle expression
is $\sin(\arcsin a+\arcsin b)$ and both arguments of $\arcsin$
are at most $1/2$.

### A right action across every nontrivial input split

Suppose $A$ is nonempty and proper. Choose the least $k$ for which
membership in $A$ varies on some $gS_k$. On this coset membership
depends only on the value in slot $k$, as in §1. For $k=2$, right
multiplication by $(1\,2)$ exchanges the two strings, contradicting
(4). For $k\ge3$ we again construct a self-adjoint $D$ violating
(4), so we can interchange the two classes if needed.

Index the first $k$ values of $g$ by $1,\ldots,k$. For $i\ne j$,
let $|i,j\rangle$ be the normalized uniform vector in $gS_k$ with
values $g(i),g(j)$ in slots $k,k-1$, respectively. Identify their
span with zero-diagonal matrices $M$ of coefficients, with the
Frobenius norm. Right multiplication by $J_k$ preserves this span
and acts there by
$$
             M_{ij}\longmapsto M_{ji}-M_{ij}+\sum_l M_{lj}
             \qquad(i\ne j).
$$
The swap with slot $k-1$ transposes the pair. Summing the other
swaps replaces the first index by each index different from $i,j$
once, since the unspecified slots are uniform.

Take $D=I-2\Pi_{-2}$, where $\Pi_{-2}$ is the spectral projector
of right multiplication by $J_k$ at $-2$. This reflection is
diagonal in the Young basis. Within the pair span the eigenspace
is precisely the skew-symmetric matrices with zero row sums.
Indeed $M_{ij}+M_{ji}=-\sum_l M_{lj}$ forces all column sums to be
equal, and summation over $i\ne j$ forces that common value to
vanish. The converse follows from the action formula.

If each class contains at least two indices, take unit vectors
$u,v$ of sum zero supported in opposite classes. On $M=uv^T$ the
reflection acts as transposition, since its skew part has row sums
zero and its symmetric part is orthogonal to the eigenspace.
Thus a unit vector on one side moves entirely to the other.

Otherwise let $i$ be the singleton index and let $v$ be a real unit
vector of sum zero supported on the other indices. Take
$M=e_i v^T$. With $\mathbf1$ the all-ones vector, the projection is
$$
        \Pi_{-2}M=
         \frac{M-M^T}{2}+
         \frac{v\mathbf1^T-\mathbf1v^T}{2k}.
$$
The right side is skew with zero row sums, and the correction to
the skew part is orthogonal to every such matrix. Its row $i$ is
$(k-1)v^T/(2k)$, so $DM$ has norm $1/k$ on the singleton class.
Its projection onto the opposite class has norm
$\sqrt{1-1/k^2}\ge\sqrt8/3>\sqrt3/2$. Taking the normalized
projection as the opposite vector contradicts (4) in this case
too.

Consequently $A$ is empty or full. By surjectivity of $F$ onto
$\mathcal O$ and (3), $B$ must then be empty or full, respectively.

### Dimensions and output translations

As in §3, propagate Paulis backwards, now starting with all $2W$
binary dimensions modulo phases. The surviving subspace $L$ has
dimension at least $2W-t$. Project $L$ to its output XOR masks,
with image $H\subseteq\mathbb F_2^W$. The kernel consists of
surviving output $Z$ parities, of dimension at most $W-r+1$ by §3.

Let $C$ be the legal output set and
$S=\{a:C\oplus a=C\}$, of dimension $s$. Every orbit of $S$ in
$C$ has $2^s$ elements, so $2^s$ divides $n!$. If two strings in
$C$ lie in the same coset of $H$, their difference is a mask in
$H$ taking at least one legal output to another. By the preceding
argument it belongs to $S$. Thus each coset of $H$ contains at most
$2^s$ legal outputs. Counting cosets gives
$$
     W-\dim H\ge\ell-s,\qquad
     2W-t\le\dim L\le (W-r+1)+(W-\ell+s).
$$
This proves the stated $T$ bound, with the extra one removed from
the kernel estimate for one-line inputs and $n\ge3$.

For $n\ge3$ and ordinary binary tableau coordinates, suppose a mask preserving
$C$ changes one of the tableaux. Consider its first changed label
$j$ in that tableau. Every standard tableau is possible there by
pairing it with itself. Label 1 is fixed. If $j=2$, the two possible
prefix shapes are exchanged. The row mask at label 3 must then take
$\{1,2\}$ to $\{1,3\}$, impossible since $1\oplus2\ne1\oplus3$.
If $j>2$, consider a prefix of $j-1$ boxes forming a single row
or a single column. The row mask at $j$ has to preserve both
$\{1,2\}$ and $\{1,j\}$, hence fixes their intersection and is
zero. The same applies to the column mask. Thus neither tableau
changes. Together they determine the entire output string, so
$s=0$. This argument also works for two row words alone.

## Checks and scope

The [finite checks](../../../tests/test_young_lower_bounds.py) compare
both regular actions to the direct Young transform, test the sign
obstructions, and construct the tableau differences over $\mathbb F_2$.
The proofs above are analytic. The new lower bounds have not been
formalized in Lean. They do not imply $\omega(n\log n)$ gates at
arbitrary depth.
