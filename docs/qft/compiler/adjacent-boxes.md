# An exterior walk with two prefix sums and no balancing iteration

18 December 2026. **Research draft.** This variant of the
[balanced box walk](balanced-boxes.md) changes which pairs share a
descriptor. Its table needs the two residue-mass lists, their prefix
sums and their first moments. No matrix-vector iteration or per-source
descriptor tree is required. The [reference](../../../experiments/adjacent_boxes.py)
computes the schedule in integers and checks small launch matrices in
floating point. The construction below also specifies how to charge for
coherent reads. A count of rotations alone cannot establish the total
Clifford+$T$ cost.

Use the [strict square or star interlacing matrix](exterior-resources.md#1-interface-and-bounds)
$A_{xy}=\alpha_x\beta_y/(x-y)$ and $A_{x*}=\alpha_x$ with $k\le K$
modes and integer coordinates in $[0,2^d)$. The star is last.
The active lists are sorted. Write
$$
 N=2d,\quad t=\lceil11d/5\rceil,\quad
 \theta=\pi/(4t+2),\quad s=\sin\theta,\quad
 r=\lceil\log_2 K\rceil,\quad g=\lceil\log_2 N\rceil .
$$
The empty geometry uses the identity. The choice $N=2d$ counts
descriptor slots, including the star slot in a square geometry.

## 1. The smallest adjacent dyadic boxes

For each width $R=2^j$, $0\le j<d$, pair a box of row sites with
one of its two immediate neighbors containing column sites. The label
gives $j$ and the sign of the row box index minus the column box index.
At the top level there are only two boxes, so the partner is always
the opposite half and only one label is needed. There are $2d-1$
finite labels. A source with no partner in a given slot uses a private
failure. Every launch prepares the same uniform superposition of
the $N$ descriptors.

A finite pair can occur at several levels. **Accept it only at the
smallest width with adjacent boxes.** To see this local test, let $p$
be the integer coordinate of the common face and define
$$
 u=|2x+1-2p|/R,\qquad v=|2y+1-2p|/R.
$$
These are distances from the face in units of a half-box, using site
centers. Thus $0<u,v<2$ and $|x-y|=R(u+v)/2$. The children are
adjacent precisely when both sites are in their near halves. Accept
only for $\max(u,v)\ge1$. At $R=1$, $u=v=1$. Each distinct pair
becomes adjacent before its two boxes first coincide, and finer
subdivision cannot restore adjacency after a gap opens.

Define the positive piecewise affine function
$$
 q(u)=
 \begin{cases}
 (100-64u)/60&0\le u\le1,\\
 (57-21u)/60&1\le u\le2.
 \end{cases}
$$
It is continuous at one. Put $D(u,v)=(u+v)\sqrt{q(u)q(v)}$.
The two bounds we need are
$$
    D\le7/5\ \text{everywhere},\qquad
    D\ge1\ \text{on assigned pairs}.
$$
Indeed write $q(u)=a(c-u)$ and $q(v)=b(e-v)$, with each parameter pair
chosen from $(64/60,100/64)$ and $(21/60,57/21)$. Apply AM–GM to
$(u+v)/2,(u+v)/2,c-u,e-v$. This gives
$D^2\le ab(c+e)^4/64\le49/25$ by the three rational substitutions.
For the lower bound, $\log D$ is concave on each of the three assigned
unit squares. Check their vertices using
$q(0)=5/3,q(1)=3/5,q(2)=1/4$.

## 2. Launches and exact amplification

For a matched pair of boxes $X,Y$ put
$$
 M_X=\sum_{x\in X}\alpha_x^2 q(u),\qquad
 M_Y=\sum_{y\in Y}\beta_y^2 q(v).
$$
The positive rank-one matrix with entries
$(2/R)\alpha_x\beta_y\sqrt{q(u)q(v)}$ has norm
$(2/R)\sqrt{M_X M_Y}$. Its entries are at most $7/5$ times those of
$|A[X,Y]|$ including the near-near quadrant. All entries of $A[X,Y]$
have the same sign, so the latter norm is at most one. Testing the
positive bound against absolute vectors proves
$(2/R)\sqrt{M_X M_Y}\le7/5$.

Conditional on the descriptor, the row launch $L$ retains $x$ and
samples $y$ with probabilities $\beta_y^2q(v)/M_Y$. The column
launch $R_c$ retains $y$ and samples $x$ with probabilities
$\alpha_x^2q(u)/M_X$. In the latter launch the signed accepted
amplitude on the flag is
$$
 h=\frac{Ns\sqrt{M_X M_Y}}{(x-y)\sqrt{q(u)q(v)}}
$$
on assigned pairs and zero on the near-near quadrant. The rejected
component has nonnegative amplitude and is orthogonal to the row
launch. The bounds above give
$$
 |h|\le Ns(7/5)\le\frac{44d}{44d+10}<1-\frac1{6d}.
$$
Here $\sin\theta\le\theta$ and $\pi<22/7$. For the star slot the
row launch selects the star, and the column launch from the star
samples all rows with probabilities $\alpha_x^2$ (their sum is one).
Use accepted amplitude $Ns$ there. In the square case the star slot
is a private failure on both sides. A star source uses a private
failure at all finite slots.

The common label includes both ranks and the descriptor. No
descriptor erasure by inference from an accepted pair is needed.
Keep misses and invalid raw source ranks on disjoint private
failure labels preserving the source and descriptor. Each launch
is an isometry, including the invalid source labels. Only one label
per finite pair contributes to the overlap. The two sampled amplitudes
times $h/N$ give $sA_{xy}$, including its sign. The star contributes
$sA_{x*}$. Thus $L^\dagger R_c=s A$ on the active labels, and all
cross terms to inactive ones are zero. The
[reflection proof](exterior-resources.md#4-coherent-one-particle-walk)
therefore gives $+LA$ after $t$ rounds, including the correct common
phase. Use the existing independent particle reflections and the two
signed permutations for exterior powers.

## 3. Two prefix fields per list

Use integer masses $m_i$ representing $\alpha_{x_i}^2$ or
$\beta_{y_i}^2$ at one binary scale. Store at rank $j$, starting at
zero, the two sums
$$
       S_j=\sum_{i<j}m_i,\qquad U_j=\sum_{i<j}x_i m_i .
$$
Use the analogous coordinates for the other list. Include the terminal
prefix, with padding contributions zero. Build the sums by reversible
scans. A finite interval inside a half-box on side $\sigma=\pm1$
of the face has **integer** weighted mass
$$
 \begin{aligned}
 W&=aR\,\Delta S-b\sigma[2\Delta U+(1-2p)\Delta S],\\
 (a,b)&=(100,64)\ \text{near},\qquad (57,21)\ \text{far}.
 \end{aligned}
$$
This is the exact sum of $m_i Q_i$, where
$Q_i=60R q(|2x_i+1-2p|/R)$ is an integer. At unit width either half
formula agrees at the site center. Use exact differences and products,
so cancellation in the moment difference costs guard bits and no
error. Only the product $p\,\Delta S$ needs a variable integer
multiplier in this expression. All other coefficients use shifts,
adds and a choice of sign. A variable power-of-two shift can be
implemented by a controlled shift network.

Use the following operations for each launch on all particle slots.

1. Use sorted joins on the source rank to get the source coordinate
   and validity. Choose the uniform descriptor by the binary uniform
   digit circuit. A source and descriptor determine the partner box
   and its two half-boxes. Fetch their three endpoint ranks and both
   prefix fields by lower bounds on sorted coordinates. In the flag
   launch do the same for the source box. A tie at a boundary places
   the query before that site. For $R=1$ use the left endpoint as
   the middle boundary. Entirely empty partners and out-of-range
   shifts use a miss label. The star samples use ordinary unweighted
   prefix fields on the row side and the known star rank on the
   column side.
2. Sample the partner **by rank** on an $r$-bit register padded to
   $2^r$. At each prefix the candidates form one interval of ranks.
   Its midpoint needs one new pair of prefix fields. Clip to the
   partner box, use the retained middle boundary to split a range
   crossing the face's half-box boundary, and compute its weighted
   cumulative sum as above. Two retained cumulative endpoints and
   the midpoint give the exact integer left mass and total. Rotate
   the current target using these two arguments. Keep the new
   endpoints for the chosen child in fresh arithmetic wires. If the
   input prefix has zero mass, disable the rotation. A nonempty
   parent with just one nonzero child uses the exact endpoint gate.
   Clamp invalid prefixes before all reads. For $K=1$ no rank
   rotation is needed.
3. In the column launch fetch the final partner coordinate for the
   flag. Use the assigned-pair predicate and exact squared gap.
   In the finite case the two arguments for the accepted probability
   are given in §4. Test all geometric validity predicates, using
   zero acceptance on a rejected pair. Apply a phase only to the
   accepted part with a negative gap. A failure bit, rank or
   descriptor forming part of the signal stays in the signal.
4. Reverse the Boolean history, including the joins, with no reversal
   of the quantum rotations. A midpoint read is controlled only by
   the already written **higher** rank bits. Its answer, two child
   masses and angle can be erased using those unchanged bits.
   Child-selection records can be erased using the final rank. This
   works on any initial target bits, since no later rotation changes
   an earlier prefix. Source validity, miss predicates and descriptor
   controls can likewise be recomputed from the retained source and
   descriptor. Write signal flags by XOR and erase their arithmetic
   controls. This returns clean arithmetic even on a nonzero launch
   target. To invert the launch itself use its literal circuit adjoint.

A batched read means one reversible sort, segmented propagation and
reverse routing as in the [lookup construction](../routing/five-thirds-audit.md#1-a-lookup-circuit-whose-inverse-works-on-failure-branches).
Repeated queries receive independent XOR outputs. For the endpoint
queries join three or six requests per particle against the same list
or the two lists, in one tagged batch if desired. Include the inverse
of every fetch in a gate count. This implementation uses $O(K)$
prefix rows and $O(r+1)$ rounds of batched reads per launch. It
does not require free indexed access. The cost of a scan per
*particle* would be different.

## 4. A common precision budget

For local clean exterior error $0<\xi\le1/2$ take
$$
 \begin{aligned}
 f&=\lceil\log_2(K+1)\rceil,\\
 E&=2+4\lceil\sqrt{12d}\rceil+3(r+g+1),\\
 C&=K[(8t+2)E+3f],\\
 b&=\max\{8+\lceil\log_2 d\rceil,\lceil\log_2(2C/\xi)\rceil\},\qquad
 u_0=2^{-b},\qquad B=b+2d .
 \end{aligned}
$$
Use the [residue mass calculation](exterior-resources.md#3-integer-moments-for-the-residue-masses)
at absolute error at most $2^{-B}$ and with $B$ fractional bits.
All positive masses are at least $2^{-2d}$, so their relative
error is at most $u_0$. Equivalently for this walk, supply positive
masses on the same grid in sorted rank order with relative error at
most $u_0$, keeping padding zero. An internal relative error at most
$u_0/2$ suffices if the last step rounds to nearest on that grid,
since this adds at most $2^{-B-1}$ in absolute error.
Every positive sum of them with the exact
weights $Q_i$ has this same relative guarantee, even at an interval
endpoint. The normalized square-root state of a partner therefore
has Euclidean error at most $2u_0$ by taking the ratio of perturbed
weights and total. There is no absolute-accuracy penalty for a
small partner box. Zeros and private misses are exact.

Compute $\Gamma=(Ns)^2$ to absolute error at most $2^{-b-4}$ on a
$b+4$ fractional-bit grid using the previous public rational sine
calculation with guard bits. Since $Ns\ge2d/(2t+1)\ge2/7$,
this also has relative error at most $u_0$. For the finite flag
let $G$ denote its integer numerator on this grid. Supply
$$
   A_0=G W_X W_Y,\qquad
   B_0=2^{b+4+2B} Q_x Q_y (x-y)^2
$$
where $W_X,W_Y$ are the full weighted integer box sums.
For a star just use $G,2^{b+4}$. The accepted probability on an
assigned pair has relative error at most $4u_0$ by its three
factors. Thus the amplitude error is at most $4u_0$. Both
amplitudes in magnitude are at most $1-1/(12d)$ because
$u_0\le1/(256d)$. The derivative of arccosine bounds the flag
half-angle error by $4\sqrt{12d}\,u_0$.

Here are sufficient unsigned widths for the stored outputs. The
first prefix takes $P=B+2d+f+1$ bits and the second $P+d$.
A weighted sum takes $W=P+d+7$ bits. Use signed scratch with extra
guard bits for the moment expression, or form the nonnegative
distance sum first and then subtract. Both flag arguments fit
$b+4+2W+1$ bits. These follow from $Q_i\le100R$, $R\le2^{d-1}$,
$|x-y|<2^d$ and the upper mass bound $2^{2d}$.

**Shorten the two rotation arguments.** For integers $0\le a\le h$,
$h>0$, shift both down, flooring, by
$\max(0,\operatorname{bitlength}(h)-2b-6)$. This changes the ratio
by at most $2^{-2b-4}$. Indeed if shifted, the new denominator
is at least $2^{2b+5}$ and both discarded fractions are below one.
The unit vectors of square-root amplitudes differ in norm by at
most the square root of twice that ratio error. Their angle is at
most $\pi/2$ times that distance, hence below $u_0$, including
near endpoints. A zero denominator disables the operation.
The [probability rotation primitive](exterior-angle-compiler.md)
therefore needs at most $2b+6$ input bits and $b$ precision bits.
Its arithmetic error is at most another $1.5u_0$. The sum fits
$3u_0$ per rank, descriptor or flag rotation. A uniform descriptor
uses public boundary angles and exact balanced branches, so this
bound also suffices for it.

The launch error before synthesis is at most $Eu_0$. The reflection
estimate counts $8t+2$ times that error per particle. Allocate the
two wedge digit preparations $3K f u_0$ by the
[original wedge rule](exterior-resources.md#5-wedges-error-and-resources).
A sufficient synthesis slot count and tolerance are
$$
 S=K(b+1)[(2t+1)(2r+1+2g)+2f],\qquad \delta=\xi/(2S).
$$
This permits binary expansion even of public digit angles. Use
phase-canceling controlled words and exact adjoints. The total clean
error is at most $Cu_0+S\delta\le\xi$. All estimates are uniform
over the unchanged geometry, and on invalid raw sources the
side-private conventions keep the two valid-invalid cross blocks
zero. In the phase estimate for a valid particle only the ideal
sampled partners need the acceptance bound. Outside the valid
subspace use masked rotations with total Boolean defaults.

## 5. Resources and limits

With $D=O(1+d+\log K+\log(1/\xi))$, the prefix sums require one
coordinate-mass product per site and two scans after the masses
have been formed. Their additional cost is $O(KD^2)$ Boolean gates
including erasure. A batched rank or boundary join costs $O(KD^3)$
gates on $O(D)$-bit records. There are $O(D)$ layers per launch.
One can retain their history through the last flag and reverse it.
The $O(KD)$ rotations in a launch each take $O(D^2)$ arithmetic
and $O(D^5)$ finite synthesis gates by the original uniform scheme.
Thus the $O(D)$ launches, mass calculation, and wedges fit the same
$O(KD^7)$ gates and $O(KD^5)$ live qubits as before.

At $K=1414$, $d=21$, the integer schedule gives $t=47$ rounds.
Each particle uses $(2t+1)(2r+1)=2185$ **computed** probability
rotations in its walk. It also uses at most $(4t+2)g=1140$ public
descriptor rotations, apart from the wedge. This eliminates the
[earlier positive iteration](balanced-boxes.md) and its tables.
It increases the number of rounds from 38, and a full comparison
must include all table reads, prefixes, synthesis and cleanup.
With $\xi=10^{-18}$ the sufficient widths are $b=87$, $B=129$,
$P=183$, $W=211$. The flag may use 514 bits before shortening and
the rotation numerator and denominator need at most 180 bits each
afterward.

The [tests](../../../tests/test_adjacent_boxes.py) check the rational
envelope bounds, unique accepted descriptor, exact prefix splits on
padded rank trees, angle truncation and precision budgets. They
also verify the two isometry Gram matrices, signed overlaps and
all post-amplification amplitudes on 255 small interlacing inputs,
plus additional sparse, asymmetric, star and padded examples.
