# A full Young QFT from a single pair of column words at each scale

There is a restricted version of the [one-sided endpoint](hecke-accuracy.md)
that suffices for the full two-index transform. At scale $r$ set
$$
       \Gamma_i=\lfloor r/i\rfloor\quad(1\le i\le r),
       \qquad m=|\Gamma|=O(r\log(2r)).
$$
Use **two identical copies** of this one shape. The input to the
intertwiner is a word of length $2m$ made by concatenating two
column readings of shape $\Gamma$, on arbitrary disjoint sets of
values. Its domain has dimension
$$
             \binom{2m}{m}(f^\Gamma)^2
                         \le (2m)!/m! .
$$
The bound uses $(f^\Gamma)^2\le m!$. No other input columns,
RSK circuit, LR basis, controlled Young matrices or individual
Fourier column preparations are required of the primitive.

The claim is a **conditional circuit reduction**. A clean
$\widetilde O(m)$ implementation of this pair intertwiner would
give a clean $\widetilde O(n)$ full Young QFT with polylogarithmic
dependence on inverse error. The implementation remains open. The
new issue compared with [ordinary outer induction](../spin/blade-group.md)
is that both ends use permutation registers and the parent tableau
is hidden. The same device used to expose it also supplies the
physical input states to the induction, without an inverse
recursive call.

## 1. A word-to-word target

Use $w(P,Q)$ for inverse RSK. Let $D$ and $R$ be the column-major
and row-major standard tableaux of $\Gamma$. A column reading of
$p$ reads columns left to right, each bottom to top. This is
$w(p,D)$, with values transported increasingly to the prescribed
set. Use the same convention at any other shape. The descents form
the columns, including singleton runs, since the top of each
column is smaller than the bottom of the next. Membership and
conversion in both directions take sorted scans.

Write $K$ for the span of the two-column-reading inputs above.
Use the hidden action
$$
 A_g w(P,Q)=\sum_T \rho_\lambda(g)_{T,P} w(T,Q)
$$
in ket notation, with ordinary orthogonal Young matrices. The sign
in [signed RSK](hecke-crystal.md) cancels. A consecutive interval
of positions has a recording tableau determined by $Q$ alone.
Indeed it is the rectification of that interval of $Q$, by inverse
permutation symmetry and restriction of Knuth equivalence to a
value interval. Hence $K$ is invariant. Its allowed $Q$ have
prefix $D$ and remaining skew tableau rectifying to $D$.

On the physical side take the vector
$$
       v=|b_{\Gamma,R,D}\rangle\boxtimes|b_{\Gamma,R,D}\rangle
$$
on successive halves with successive value sets. Here $b$ denotes
an inverse Fourier column, and $\boxtimes$ uses literal word
concatenation, shifting the second alphabet. This one vector has
a [clean signed-orbit preparation](one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
Let $H$ be the span of its ordinary left translates. Equivalently
it has the orthonormal basis
$$
 |X;p,q\rangle_{\rm phys}
    =L_{s_X}\big(|b_{\Gamma,p,D}\rangle
                           \boxtimes |b_{\Gamma,q,D}\rangle\big),       \tag{1}
$$
where $X$ is the set of first-half values, $s_X$ maps the two
halves increasingly onto $X,X^c$, and $p,q$ are arbitrary.
Indeed translations within the halves already span the two
irreducibles. Different sets give disjoint supports.

The hypothesis is an isometry $U$ on $K$ with clean output and
$$
              L_g U=U A_g,\qquad v\in U K .                         \tag{2}
$$
The orbit of $v$ has dimension $\dim K$, so the range is exactly
$H$. Such intertwiners exist abstractly. The multiplicity of
$\lambda$ in $K$ is the number of allowed recordings, namely
$c^\lambda_{\Gamma,\Gamma}$ by the
[jeu de taquin LR rule, Theorem A1.3.1](https://math.berkeley.edu/~corteel/MATH249/08.0_pp_286_560_Symmetric_Functions.pdf#page=148).
The action on (1) is outer induction and has the same multiplicities.
The choice of unitary on each copy space is free. In particular
(2) does **not** assume that the canonical $F^\dagger C$ already
has the specified image on $K$. Matching the recording projection
to the physical one is part of the problem.

## 2. Two restrictions that keep the input legal

**Low values.** For any word $z$ gather its letters $1,\ldots,t$
as a subword $y$, keeping their positions and all higher letters.
Applying $A_g$ to $z$ for $g\in S_t$ is precisely applying it to
$y$ and scattering back. Indeed $P(y)$ is the low prefix of
$P(z)$. In the inverse word the change preserves the insertion
tableau of the first $t$ positions, with entries transported to
the old low positions, since $Q(y)$ stays fixed. Inserting the
unchanged remaining letters preserves the entire inverse insertion
tableau and the recording path after $t$. This proves the claim
with the correct matrix entries by Young restriction. The same
argument works for **any** replacement of $P(y)$ at fixed shape
and $Q(y)$.

In a concatenation of two column readings, the low letters in
each child are still a column reading, of a subdiagram. This need
not hold if one gathers the **high** letters instead.

**Completing the children.** Given any two column readings whose
shapes fit $\Gamma$, with a marked cut and total length $t$, add
larger numbers to each tableau in row order to complete $\Gamma$.
Use disjoint consecutive intervals of new numbers. Insert these
letters in their column-reading slots. This is reversible by
sorted joins, with no RSK. An action $A_g$ on the original word
now costs
$$
                         U^\dagger L_g U                             \tag{3}
$$
on the completed word, fixing all values above $t$. Low restriction
proves that every filler position and value is unchanged. Both
original child recordings also stay fixed, so padding and any
computed controls erase. The permutation $g$ can be supplied
coherently. Only ordinary multiplication needs the control. For a
bypassed action take $g=1$ on valid data, or use controlled calls
on branches without a legal input.

## 3. Reading one prefix without enlarging the public shape

Given $z$ in $K$, suppose the first $t$ cells of $P(z)$ have shape
$\lambda\subseteq\Gamma$. No shape oracle is supplied. We implement
the isometry
$$
      w(P S,Q)\longmapsto |\lambda,P\rangle\,|w(D_\lambda S,Q)\rangle,
              \qquad |P|=t,                                      \tag{4}
$$
where $S$ is the remaining path. The second register is independent
of $P$ at fixed $\lambda,S,Q$. By §2 work on the gathered low word
with its induced cut. A change at fixed low recording preserves the
cut, all high letters and both child recordings.

**The first column is free of endpoint calls.** Reverse the gathered
word, which transposes its insertion tableau and changes its
recording by a fixed bijection. Use [one reversible row](hecke-rsk.md)
to get final top entries, append times and the timed sequence of
bumps. Save the top entries. Replace them by $1,\ldots,k$ in order
and increasingly rerank the bump values onto $k+1,\ldots,t$,
leaving every time unchanged. Invert the row and reverse the word.
Indeed the lower insertion and recording rows are exactly the
correspondence on the bumps. In the desired new pair the lower
insertion rows are reranked and all recording rows unchanged, so
uniqueness of inverse insertion gives exactly the stated new bump
sequence. This implements column replacement at the original
recording, in quasilinear gates.

**One doubling round.** Suppose the first $b$ columns are now
column-major on the lowest $s$ letters. The remaining $u=t-s$
letters of the insertion tableau occupy a translated straight
diagram $\mu_i=\max(0,\lambda_i-b)$. If $u=0$ skip the round.

1. Apply (3) to move these $u$ letters to the front, exchanging
   the two value intervals in order. The $u$ letters originally
   carried exactly $[\mu]$, since the shift by $b$ adds the same
   content to every cell. By Schur's lemma the new insertion
   tableau is $P_{\rm rest}$ followed by a unit suffix vector
   independent of $P_{\rm rest}$ at fixed shape. In particular
   there is no requirement that the suffix be a single tableau.
2. Gather the **lowest** $u$ letters now. Each child is a column
   reading, say of shapes $\alpha,\beta$. Both shapes fit $\mu$.
   For the first this follows by prefix growth. For the second
   use rectification of the recording suffix, whose shape is
   contained in the original outer shape since slides only remove
   outer corners from its envelope. The cut may vary across the
   superposition.
3. Put $h=\#\{i:\Gamma_i\ge b\}$ and $B=(b^h)$. Prepend the
   fixed rectangle word $w(D_B,D_B)$ as a direct sum to the
   gathered word. This simply adds $b$ full columns to the
   **first child**. Its new shape is $B+\alpha$. For every row
   $i\le h$,
   $$
             b+\alpha_i\le b+\max(0,\lambda_i-b)\le\Gamma_i .
   $$
   Below $h$ both terms are zero. Thus the two children still fit
   the very same public pair. This is why the first round was
   done separately.
4. Use (3) on this padded word to exchange the rectangle and
   the $u$ remaining values. Apply the [rectangle display and
   replacement](hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
   to the first $bh$ positions. Save the first $b$ columns of
   $P_{\rm rest}$ and make them column-major on the smallest
   labels, increasingly reranking the rest. Undo the exchange
   using (3) and remove the fixed rectangle. The display change
   keeps the full recording tableau, so in particular both child
   recordings remain legal for the reverse call.
5. Scatter back and undo step 1. By low restriction the suffix
   vector was unchanged, and the same columns were saved on every
   branch. The reverse exchange therefore has exactly the suffix
   it needs. The old $s$ entries are restored and the first $2b$
   columns are now canonical.

Run at $b=1,2,4,\ldots<\Gamma_1$. The current $s$ is the number
of saved cells. The remaining original labels are recovered
by complementing the saved labels, so each new list can be
translated back to original labels. Sorting the saved columns
gives the shape and ordinary standard tableau. All counters and
masks erase from the saved data and the current word. This proves
(4) in at most $8\lceil\log_2\Gamma_1\rceil$ calls to $U$ or its
inverse. At $t=0$ the extractor just reports the empty tableau.
It is unnecessary to decode a full parent of size $2m$.

## 4. Feeding the output back into the next merge

On the physical image let $E_t$ be $U^\dagger$ followed by (4).
For the first $t$ labels it extracts the ordinary Young carrier
and leaves an opaque spectator. The domain consists of the
summands with prefix shape contained in $\Gamma$. In particular
the vector $v$ lies in this domain at $t=m$. Its exposed index
is exactly $R$. Replace it by an arbitrary supplied $p$ and run
$E_m^\dagger$. The result is (1) at the initial set with $p,R$.
This follows from intertwining on the whole irreducible copy,
including the phase. Exchange the two physical halves by left
multiplication, repeat with $q$ and exchange back. This prepares
(1) for the initial set without any assumed state preparation
except $v$.

For a merge of child shapes $A,B$ of sizes $a,b$ with $a+b\le r$,
extend their tableaux by deterministic larger entries to $\Gamma$.
Keep the child shapes as spectators. Prepare the two carriers as
above and use ordinary left multiplication to distribute the
first $a+b$ values according to the input subset, in order on
each child. Give the remaining slots the larger labels in two
fixed increasing intervals. Erase the subset against the locations
of the low values in the physical word, which are exact on every
summand. Under $S_{a+b}$ the embedded space carries precisely
$\operatorname{Ind}([A]\boxtimes[B])$, by the rank changes within
each child. Finish with $E_{a+b}$. Every possible output shape
fits $\Gamma$ since its $i$th row has length at most $(a+b)/i$.
This is a one-sided merge with completely unrestricted spectators.

With $d=\lceil\log_2\Gamma_1\rceil$, the merge uses at most
$5(1+8d)$ endpoint calls including adjoints. Four occurrences
of $E_m$ or its inverse load the children and one occurrence of
$E_{a+b}$ reads the answer. The other gates and work cost
$\widetilde O(r)$. Each address conversion uses padded sorts,
ranked joins and scans, including the coherent cut in §3.

Apply these merges on the [balanced one-sided tree](../spin/blade-group.md#1-what-the-binary-subset-sees)
with public $r$ equal to the current node size or its next power
of two. The one-sided cost obeys
$$
 T(r)\le T(\lfloor r/2\rfloor)+T(\lceil r/2\rceil)
          +O(\log(2r))\,C(r,\delta)+\widetilde O(r)
$$
for node-size convention and call cost $C$. The
[four-use decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
then supplies the standard two-index QFT and clears all copies.
There are $O(n)$ calls in total since
$\sum_{j\ge1}j/2^j<\infty$. A sufficiently small
$\delta=\Theta(\epsilon/n)$ per call and an inverse-polynomial
share of the remaining error per ordinary gate suffice by a clean
hybrid. Every adjoint acts on its ideal image in that hybrid.
With quasilinear call cost and work the sum over levels is
quasilinear, even retaining all spectator registers to the root.

The [small-size checks](../../../tests/test_endpoint_pair.py)
exercise the low-value restriction, the exact first-column change,
the doubling fit and the two physical loading steps, including a
nontrivial complex change of basis in a multiplicity-two sector.
They do not compile (2).
