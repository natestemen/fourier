# A near-linear crossed transform for balanced rectangles plus one box

15 December 2026. Let $A=(r^p)$, $\rho=(r+1,r^{p-1})$,
$m=2(pr+1)$ and $L=p+r$. Use four identical outside shapes
$\rho$ in the [crossed $9j$ transform](../recoupling/square-recoupling.md).
This note derives a clean circuit with gate count
$$
           \boxed{\widetilde O\big(p(p+r)\big)}.               \tag{1}
$$
In particular this is $\widetilde O(m)$ for $p=O(r)$, including
squares. For coherent dimensions use public caps $P$ on $p$
and $L_*$ on $p+r$, giving $\widetilde O(P L_*)$.
The tildes hide polynomial factors in logarithms of these caps
and inverse operator error. Use compact partitions and the two
real copy conventions below. The result is a circuit derivation
with small matrix and spectral checks. There is no end-to-end
finite-gate compilation or unrestricted QFT bound here.

The key choices are to **peel only one side** of each letter
pair, and to prepare the other side by a sequence of gapped
projections. These operations use the
[compact four-corner representation](box-walk.md).
Most of the proof concerns the budget for those projections.
Paying a full content readout inside an amplification loop of
length $p$ would lose the improvement.

## 1. Two descriptions of a state

Use real Schur bases in the symmetric tensors
$$
 {\rm Sym}^n((V_0\oplus V_1)\otimes(W_0\oplus W_1)),
 \qquad V_i=W_i=\mathbb C^p .
$$
Call the two sides left and right. Fix the unit highest vector
on each of the four margins. In the four-corner basis, the
registers are the four partitions and the incident binary
couplings in the [short-path convention](box-walk.md).
In the total-shape basis they are $T$ and the two LR indices
$a,b$. The latter denotes a tensor with one common paired
Specht state $\Phi_T$ and two direct-sum highest vectors
$v_{T,a},v_{T,b}$. By the [normalized Schur identity](box-decoder.md)
the change of basis **is** $K$. We construct its inverse,
preparing the total-shape state in the corner coordinates.
The tensor slots give a proof model. The circuit never expands
the $m$ individual letters.

We use three primitives from the [compact walk proof](box-walk.md).

* Expose a paired slot by the isometric inclusion from
  $\mathrm{Sym}^n$ into $\mathrm{Sym}^{n-1}$ times a distinguishable
  pair. The four-corner amplitude to remove row $i$ from $\tau$
  is $\sqrt{\Delta_{\tau-e_i}/(n\Delta_\tau)}$, followed by
  short path exchanges. Here $\Delta_\tau=d_\tau/|\tau|!$ with
  $d_\tau$ the Specht dimension.
* Test that a particular half-letter is of a specified colour
  and the rest of that colour is the determinant $A$. On the
  bent path this is a normalized contraction of an up step and
  a down step, called the cup projector. These tests, exposure,
  their inverses and signed swaps cost $\widetilde O(p)$ each.
* With a bounded number of distinguished letters, a sum of
  transpositions of one right letter with all the old right
  letters has a block encoding at scale $O(L)$ costing
  $\widetilde O(p)$ gates. The degree-one interlacing transform
  in the [exterior circuit](../compiler/exterior-compiler.md) implements
  the nontrivial path exchanges. A full coherent integer content
  readout costs $\widetilde O(pL)$ by phase estimation.
  All three costs include scans of the quantum shape registers.

## 2. Asymmetric exposure

Starting with the $m$-letter space, expose $y$ first. On the
**left only**, require colour 1 and remove its highest coordinate
leaving $A$ in that colour. Keep the right half unrestricted.
Next expose $x$ from the remaining symmetric slots and do the
same on left colour 0. Exposed order in storage is $y,x$.
The order of adding letters back in the Young path is $x,y$.
On the left discard the known highest coordinates by inverse
cup preparation. On the right keep both letters.

Each step has known constant-on-input successful amplitude.
For clarity let $n$ be the number of paired slots immediately
before a step. It changes a margin $\rho$ to $A$. If the old
total $U$ acquires one box to make $T$, the paired Specht
vector restricts with amplitude $\sqrt{d_U/d_T}$. The projection
of the left unitary-group factor contributes
$$
          \sqrt{\frac{\Delta_T\Delta_A}
                       {\Delta_U\Delta_\rho}}\ W_{\rm step} .
$$
This is the one-letter version of the
[normalized placement trace](box-decoder.md#3-from-overlaps-to-actual-cg-amplitudes).
Indeed if the other margin is $B$, averaging the Specht index
of $U$ gives $\binom{n-1}{|A|}$ placements, projections
$\sqrt{\Delta_U/(\Delta_A\Delta_B)}$ and
$\sqrt{\Delta_T/(\Delta_\rho\Delta_B)}$, and residual trace
$d_A d_B W_{\rm step}/d_U$. Here $W_{\rm step}$ is ordinary
Specht recoupling from coupling the singleton at the margin to
adding it last. On the right the entire inverse CG embedding
along that branch is retained, with unit norm. Multiplying gives
$$
       b_n W_{\rm step}, \qquad
       b_n^2=\frac{\Delta_A}{n\Delta_\rho}=\frac{L}{np}.       \tag{2}
$$
Summing over **all** permitted predecessors and copies is an
isometry after dividing by $b_n$, by orthogonality of the
ordinary branching maps. Different totals remain orthogonal
on the right. This is also true on the enlarged intermediate
space with one loose right letter, since it is a spectator
and the argument is an intertwiner identity. In particular the
second amplification needs only the legal intermediate sector,
not a reflection about the image of the first amplification.

Attenuate to a public amplitude $\sin(\pi/(4j+2))\le b_n$
with $j=O(P)$, using $np/L\le 2p^2$. Execute ordinary coherent
amplification **separately** for the two steps. All initial
validity tests check local shapes, colours, paths and zero work.
No previous exposure is nested in the second loop. Denote this
normalized isometry by $D$. Its gate count is $\widetilde O(p^2)$.

In total-shape coordinates $D$ has a convenient expression:
$$
 D K^\dagger|T,a,b\rangle
    =\sum_{\nu,s} W^{(\nu)}_{as}\,
               |\nu;\,s,T,b\rangle .                         \tag{3}
$$
Here $\nu$ couples the two old rectangles, $s$ is a path
$\nu\nearrow U\nearrow T$, and the ket denotes a left rectangular
line and the normalized right inverse CG embedding of $v_{T,b}$
along that path. The notation describes a vector. The circuit
does not have a readable register for $\nu$ in these coordinates.
The entries $W^{(\nu)}_{as}$ are the overlaps of the factor
pairing $(A,x),(A,y)$ through $\rho,\rho$ with the rectangular
pair followed by the path $s$. Equation (3) follows by composing
the two placements above. In particular $D^\dagger$ followed by
its clean-work projection sends an individual ket on the right
to $\sum_a W^{(\nu)}_{as} K^\dagger|T,a,b\rangle$.

## 3. One predecessor of full rank

Use the [exact copy count](box-channels.md) and
[principal-angle calculation](box-decoder.md#2-a-common-predecessor-for-both-copies).
For $\delta_i=T_{p+i}$ and $\lambda_i=r-\delta_{p+1-i}$ choose
$\nu=(r+\lambda,\delta)$ when $\delta_1\le r$. Otherwise
subtract a box in each of rows $p,p+1$ from $T$. These are the
only cases. The chosen $\nu$ has $k=c^T_{\rho,\rho}$ paths,
where $k=1$ or $2$. Use $W$ for its square overlap block.
The following facts were proved in that calculation:
$$
       I/6\le G=W^{\mathsf T}W\le I,\qquad W=G^{1/2}
                         \ \text{in the polar copy basis}.   \tag{4}
$$
The second identity chooses the same real basis at the two
output couplings. For example, write $u,v$ for the successive
contents of a path, $c=r-p$, $D_0=\operatorname{diag}((u-c)/L)$,
and $S$ for the Young swap on these paths. Then
$$
 4G=(I+D_0)(I+S D_0 S)-(I-D_0^2)S/(u+v-2c).
$$
The exceptional seam has $u=c+1,v=c$ and $S=-1$. In all cases
a path is specified by its ordered contents given $\nu$. There
are two paths precisely when $|u-v|>1$, in which case their
contents are reversed. Use decreasing first content for path
order. This fixes the small matrix before erasing $T$.

It remains to generate the kets in (3) without paying the inverse
of the small CG amplitude in [the earlier decoder](box-decoder.md).
We do this in the space **after** the two left contractions.
On the right put
$$
       J_x=\sum_{i\ {\rm old}}(i\,x), \qquad
       J_y=\sum_{i\ {\rm old}}(i\,y)+(x\,y).
$$
The sums act on the right alphabet only. They commute. They
have integer eigenvalues equal to the path contents, by
Schur–Weyl duality and the Young branching rule. For fixed
$\nu$ the simultaneous eigenspace for $(u,v)$ retains the full
right copy space. No degeneracy is resolved by assuming a simple
quadratic Casimir.

## 4. A spectral estimate at each requested content

For an arbitrary shape $U$ let $\mathcal A,\mathcal R$ be its
addable and removable contents. Including a possible new row, put
$q_a=\Delta_{U+\square_a}/\Delta_U$. The hook formula, or its
telescoping over equal rows, gives
$$
 F(z)=\frac{\prod_{b\in\mathcal R}(z-b)}
            {\prod_{a\in\mathcal A}(z-a)}
       =\sum_{a\in\mathcal A}\frac{q_a}{z-a}.
$$
For instance with one zero padding row and shifted coordinates
$z_i=U_i-i$ for $1\le i\le d$, the product is
$(z+d)^{-1}\prod_i(z-z_i)/(z-z_i-1)$. The final zero cancels
the extra pole. Residues are exactly the one-box hook ratios.

For **every** requested addable content $u$ one has
$$
              \sum_{a\ne u}\frac{q_a}{(a-u)^2}\le q_u .        \tag{5}
$$
Indeed $g(z)=(z-u)F(z)$ has $g(u)=q_u$ and
$g''(u)=-2\sum_{a\ne u}q_a/(a-u)^2$. On the other hand
$$
 \frac{g''(u)}{g(u)}
   =\left(\frac{g'(u)}{g(u)}\right)^2
    -\sum_b\frac1{(u-b)^2}+\sum_{a\ne u}\frac1{(u-a)^2}
   \ge -2 .
$$
On either side of $u$ the terms of the last two sums alternate,
starting with a removable content at distance at least one.
Discarding a dimension-forbidden new row on the left of (5)
only weakens the estimate.

Here are the two seed projectors used in order. Each acts on
the right half of the compact representation.

* $P_1$ requires $x$ in colour 0 and $y$ in colour 1, with
  both old colour spaces in their determinant lines. These
  are two cup tests. On each $\nu$ it selects the single state
  $v_\nu\otimes e_1\otimes e_{p+1}$ in addition order $x,y$.
* $P_2$ requires $y$ in colour 1 and the entire remaining
  colour 1, **including $x$ when present**, in its determinant
  line. In the stored order $y,x$ test the first two steps
  $(+,-y)$ of that colour's path by the cup projector, leaving
  a possible $-x$ step untouched. This is a test on the old
  letters plus $x$ and commutes with $J_x$ and with the old
  total. It would be incorrect to require $x$ still to have
  colour 0. In a fixed $\nu\nearrow U$ branch, $P_2$ is rank
  one when nonempty. The restriction of $U$ to $(\rho,A)$ has
  multiplicity one. For example $U/A$ splits into top and
  bottom pieces when the lower part is at most $r$, and the
  one-box duality test fixes the upper shape uniquely given
  the lower one. Alternatively the product of $A$ with
  $\rho$ has multiplicities at most one by the one-box path
  and the two eigenvalues of the rectangle times a singleton:
  at fixed $U$ there are at most two rectangle predecessors,
  and the projection onto the first top addition has diagonal
  $(1+(u-c)/L)/2$ and the opposite predecessor has the
  complementary diagonal. In the two-predecessor case the
  trace is one. The first projected vector lies on the selected
  line, since $y$ was a spectator.

In the second argument for multiplicity one, the predecessors
are obtained by decreasing a part of the unique reflected pair
with excess one. The normalized involution for the first
rectangle coupled to $x$ has diagonal $(u-c)/L$ by averaging
it with its image under interchange of the two rectangles,
as in [the Gram calculation](box-decoder.md#2-a-common-predecessor-for-both-copies).

Let $\psi$ be either normalized seed in its invariant sector.
For the corresponding $J$, its spectral probabilities are
$$
 w_a=\|\Pi_{J=a}\psi\|^2=\frac{L}{p}\,q_a h_a,\qquad
                 0\le h_a\le1.                               \tag{6}
$$
This is exactly the single CG overlap of §2 **before** multiplying
by the paired Specht dimension ratio. $h_a$ is the squared norm
of the ordinary recoupling column, zero for a missing channel.
For the chosen path $t$ the two requested $h$'s multiply to
$G_{tt}$. Indeed inserting the intermediate $(\rho,A)$ projection
leaves the final two-margin projection unchanged, and the
intermediate coupling is multiplicity free. Therefore each
requested factor is at least $1/6$. This includes the seam.
Combining (5) and (6), with $u$ denoting the requested content
at the current step, gives
$$
             \sum_{a\ne u}\frac{w_a}{(a-u)^2}\le 6 w_u .        \tag{7}
$$
A small $w_u$ is allowed. The other nearby eigenvalues have
correspondingly little weight.

## 5. Coherent preparation without an inverse-overlap penalty

We give the filtering argument explicitly. Put $H=J-uI$,
$\Pi=P_i$ for the appropriate seed test and use Pauli matrices
$Z,X$ on an extra qubit. For positive $s$ define
$$
 B_s=H\otimes Z+sI\otimes X,\quad
 Q=\Pi\otimes|0\rangle\langle0|,\quad
 M_s=(I-Q)B_s .
$$
The right kernel of $M_s$ is $B_s^{-1}\operatorname{ran}Q$.
Every nonzero singular value is at least $s$, since
$M_sM_s^\dagger\succeq s^2(I-Q)$ and its image is precisely
$\operatorname{ran}(I-Q)$. This bound is global, even on sectors
where the seed test has another rank. Within the desired sector
the kernel is the line of
$$
    z_s=B_s^{-1}|\psi,0\rangle
        =\sum_a\frac{(a-u)|0\rangle+s|1\rangle}
                      {(a-u)^2+s^2}\otimes\Pi_{J=a}\psi         \tag{8}
$$
up to the display order of tensor factors. It is essential to
follow the actual seed line in each invariant sector. We do
not impose a multiplicity-one assumption on the final eigenvalue.

Start at $|\psi,1\rangle$, take $s_0$ a public power of two at
least $\max(1,\|H\|)$, and follow normalized lines at
$s_0,s_0/2,\ldots,1$. The first overlap is at least $1/\sqrt2$.
For $s/2$ and $s$, the inner product before normalization sums
$w_a((a-u)^2+s^2/2)$ divided by the two denominators in (8).
It is positive and at least $\|z_s\|^2$, while
$\|z_{s/2}\|\le2\|z_s\|$. Thus each step has overlap at least
$1/2$. Finally project onto $J=u$ and the flag one. By (7)
the squared overlap is
$$
      \frac{w_u}{w_u+\sum_{a\ne u}w_a/(1+(a-u)^2)}
          \ge\frac17 .
$$
Each overlap is real and positive. The final vector is precisely
$\Pi_{J=u}\psi/\sqrt{w_u}$ with the input phase preserved.

For clarity about actual unitary implementation, use
[singular vector transformation, Theorem 26 of Gilyén, Su, Low
and Wiebe](https://arxiv.org/pdf/1806.01838#page=27). A block
encoding of $M_s$ has normalization $O(L_*+s)$ by adding the
controlled blocks and applying the seed test. Its right kernel
projector can be block encoded to error $\eta$ with
$\widetilde O((L_*+s)/s)$ normalized calls. For example use
the odd polar transformation above the singular gap, test
for failure in its output block, then undo the transformation.
Compression back to the original ancillas gives $I-R^\dagger R$
where $R$ is the transformed good block. It is the identity on
the kernel (odd polynomial) and $O(\eta)$ elsewhere at suitable
precision. The integer endpoint projector costs
$\widetilde O(pL_*)$ gates by content readout and uncomputation.

Apply the same polar theorem to the product of each adjacent
pair of projectors, with a constant singular cutoff below
$1/\sqrt7$. The start projector is $\Pi\otimes|1\rangle\langle1|$.
On each occupied sector this carries the normalized source
line to the normalized destination with the positive phase of
(8). At the last projection the image is the particular
normalized projected vector, even if the endpoint has higher
rank. The block encodings are built **directly** from $J,\Pi,s$.
No reflection is implemented by re-running a previous state
preparation. Thus the loop cost is a sum over scales, bounded
by $\widetilde O(pL_*)$. Step two uses $P_2$ directly, without
repeating step one. The proof may condition on $\nu,U$ because
the relevant operators preserve these sectors. There is no
classical access to either label inside this routine.

## 6. Recombining the copies and erasing all labels

Let $s,t$ index the $k$ paths at the chosen $\nu$. These are
path labels, distinct from the positive filter scale of §5.
The following small contraction suffices. Write
$R=G^{-1/2}$, $a_0=\sin(\pi/130)$, and set
$$
 h_{st}=\begin{cases}
    1,&s=t,\\
    \sqrt{1-1/(u-v)^2},&s\ne t ,
 \end{cases}
 \qquad
 C_{st,ab}=a_0\frac{\sqrt{kG_{tt}}}{h_{st}}R_{sa}R_{tb}.       \tag{9}
$$
The off-diagonal case has $h_{st}\ge\sqrt3/2$. In particular
$\|C\|\le a_0\sqrt2(2/\sqrt3)\,6<1/2$ by (4).
Use a flag dilation of $C$ on the at most four copy coordinates.

1. Reversibly relabel $T,s,t$ by $\nu$, the sorted pair of
   contents, and the two path choices. The data recover $T$ by
   the unique additions at those contents. Erase all other
   records before mixing $\nu$. Run inverse rectangular exterior
   Hahn on $\nu$ and attach the two right seed cups. This
   prepares a left rectangular vector paired with the right
   rectangular vector and the two right letters, expressed
   entirely in corner coordinates. No $\nu$ register remains.
2. Use path $t$ to order the contents and apply §5 twice.
   The result, suppressing the control records, is
   $$
        \sum_j \frac{W_{jt}}{\sqrt{G_{tt}}}
                         |\nu;\,t,T,j\rangle .                \tag{10}
   $$
   The unnormalized projection has coefficient
   $\sqrt{\Delta_T\Delta_A^2/(\Delta_\nu\Delta_\rho^2)}\,W_{jt}$
   by the placement identity. The two successive positive
   normalizations divide by its column norm. Neither stage
   needs to compute that common density ratio.
3. For $s\ne t$ swap $x,y$ on the right only. Project onto the
   ordered contents of path $s$ by the two JM readouts. This
   gives $h_{st}$ times the same copy vector carried on path
   $s$. For $s=t$ just keep that path. The swap acts on paths
   by the Young matrix and leaves the right copy vector untouched.
   Postselect the $t$ label coherently onto the uniform vector
   of the $k$ paths. The sorted contents and choice $s$ are
   recoverable from the ordered JM readouts. Use those readouts
   to erase the controls, then reverse the readouts. This avoids
   leaving a path record on the two-copy superposition.
4. Apply the adjoint of the normalized two-step isometry of §2,
   testing its zero work. Every projection in this sequence
   has its own flag, all tested together. Equations (3), (9)
   and (10) make the entire good block
   $$
          a_0\sum_{a',b'} (WR)_{a'a}(WR)_{b'b}
                            K^\dagger |T,a',b'\rangle
                = a_0 K^\dagger |T,a,b\rangle .               \tag{11}
   $$
   In particular the off-diagonal swap factor, the path-erasure
   amplitude and the two different column norms cancel. Treating
   the two individually normalized columns in (10) as an
   orthogonal pair would give an incorrect transform.

Exactly 32 ordinary amplitude-amplification iterations restore
amplitude one because $(2\cdot32+1)\arcsin(a_0)=\pi/2$.
The end reflections use ordinary real positive rotation signs.
This is a constant multiplier of the whole construction. The
inverse gives $K$ itself. The proof uses projections to describe
blocks of unitaries. No experiment, branch measurement, sampled
content, or read-only memory of all partitions is required.

## 7. Resources, errors and limitations

| Operation | Gates up to logarithms |
|---|---:|
| Two asymmetric exposures or their adjoints | $O(P^2)$ |
| Elementary rectangular inverse Hahn on the predecessor | $O(PL_*)$ |
| One normalized JM block or seed test | $O(P)$ |
| Both spectral transfers and content erasure | $O(PL_*)$ |
| Copy rotations, small flags and label conversions | $O(P)$ |
| Amplifying the complete block | 32 iterations |

The Hahn cost uses the [elementary spin cascade](../recoupling/hahn-circuit.md)
on at most $P$ particles with $O(L_*)$ sites. This bound does
not depend on a polylogarithmic single-particle Hahn circuit.
For a public letter cap $M$ with $p=O(r)$ one can bin $L$ by
powers of two. In a bin $U/2<L\le U$, take
$P=\min(U,\lceil C M/U\rceil)$ with a fixed aspect-ratio
constant $C$ large enough since $pL=O(M)$. Only logarithmically
many such schedules are needed. Mask by the unchanged margins,
route registers and clear the masks. This gives a coherent
$\widetilde O(M)$ bound even when the height varies.

The short path arithmetic and mass estimates are covered by
[the walk proof](box-walk.md). Contents and forbidden moves
use exact integer tests. All two-path formulas have bounded
condition by (4) and (9). The flag dilation of a strict
contraction can use the positive square roots of
$I-C^\dagger C$ and $I-CC^\dagger$ by a converging power series.
Use reversible fixed precision, synthesize bounded-size rotations,
and erase the computing registers using unchanged controls.
For (2) choose the common attenuation with constant slack.
Colour and path counts are fixed-arity records with $O(\log M)$
bits per entry. Any shape-dependent arithmetic on whole rows is
charged as a scan.

For error $\epsilon$ allocate inverse-polynomial shares of
$\epsilon$ in the caps to the elementary gates, block encodings
and Hamiltonian simulations. For a polar transformation whose
compressed action has error $\eta$ on the desired unit vectors,
the clean isometry error including leakage is at most
$\sqrt{2\eta}$ by the real overlap bound. Use squared tolerances
there. The kernel projectors of §5 are evaluated with their
own clean ancillas at each use. Replacing ideal compressed
projectors by accurate block encodings inside a bounded-degree
singular transformation is stable. More explicitly, for a
Hermitian contraction $A$ one may complete its block by the
canonical dilation with off-block $\sqrt{I-A^2}$. Perturbing
$A$ by $\eta$ changes this dilation by $O(\sqrt\eta)$ by the
positive square-root inequality. For general contractions apply
this argument to the Hermitian dilation. The compressed singular
transformation depends only on its encoded block, so telescoping
the polynomial-length ideal dilation sequence suffices. This
argument has bounded nesting depth, since successive kernel
transfers are separate circuits. Physical gate substitutions
telescope in the full circuit including all inverse calls.
Together these observations require logarithmic guard precision
up to constant factors. The estimate is about bounded-arity
gate count, with classical computation of standard polynomial
phases as in the cited singular transformation.

### Checks and scope

The [balanced reference](../../../experiments/box_balanced.py) builds the
two compressed exposures, right JM matrices and actual copy
transport. It uses dense spectral projection for small checks.
The [tests](../../../tests/test_box_balanced.py) independently rotate
Young subduction into the polar copy gauge, with the input
flip signs fixed before comparison. All entries agree within
$4\cdot10^{-15}$ on the local run for $(p,r)=(1,2),(2,1),
(2,2),(3,1),(4,1)$. Tests include the $p=r=3$ orthogonality
check, actual shifted-kernel lines for both marks, a direct test
of the normalized copy contraction (11) and interlacing stress
cases. The [walk checks](../../../tests/test_box_walk.py) separately
cover signed mixed exchanges, cup tests and the two JM actions.
These tests do not compile all polynomial phases or simulate a
large finite-gate implementation.

The restriction to these four margins is substantive. The
rank-one seed inside each intermediate sector uses multiplicity
one for $(\rho,A)$ and the final small contraction uses a uniform
lower bound on the selected path Gram matrix. An arbitrary
tree node of the [full QFT](../recoupling/recoupling-tree.md) has neither
promise. The result therefore changes the bound for the marked
rectangular family only.
