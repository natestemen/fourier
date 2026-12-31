# A weak entanglement test for the hidden exchange

Can one join two short cycles into one long cycle **while touching
only half of the registers**? There is a precise version of this
question in which both states are cheap to prepare and any
inverse-polylogarithmic success probability suffices. The restriction
on which registers can be touched carries the difficulty.

This gives a weaker hypothesis for the
[two-involution reduction](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform).
It replaces its first involution, the exchange of two hidden left
indices. It still needs the second, one public matching on a Young
tableau. Neither fast gate is established here.

The equivalent [purity criterion](#4-an-encoder-with-no-tableau-readout)
gives another way to search. Send a permutation into **any two
banks of qubits**. On each shape just one sufficiently large
Schmidt coefficient connecting the two banks to their respective
hidden indices suffices. No conventional basis in either bank
is prescribed.

## 1. A test entirely in permutation coordinates

Let $G=S_n$, $D=n!$, and fix a shape $\lambda$ of dimension $d$.
Use four permutation registers in the order $(a,b,x,y)$. The first
two are live. The last two are a reference. Prepare the first of
these two unit vectors, run a candidate circuit $B$ on the live
registers with blank work, and project the four registers onto
the second vector. **Ignore the output work** $Z$ in this test.

$$
\begin{aligned}
 U_\lambda(a,b,x,y)
   &=D^{-2}\chi^\lambda(a x^{-1})\chi^\lambda(b y^{-1}),\\
 V_\lambda(a,b,x,y)
   &=D^{-2}\chi^\lambda(a x^{-1} b y^{-1}).                    \tag{1}
\end{aligned}
$$

The same $B$ is used for every shape, without a shape label. It
can be arbitrary, including complex amplitudes, shape leakage,
and entanglement with its work. We need a circuit and its adjoint.
Write
$$
  v_\lambda=(\langle V_\lambda|\otimes I_Z)
                   (B\otimes I_{xy})|U_\lambda\rangle,
     \qquad p_\lambda=\|v_\lambda\|^2.                         \tag{2}
$$

**Claim.** Suppose $p_\lambda\ge\alpha>0$ for every shape,
with a known lower bound $\alpha$. On two permutation registers of
the same unknown shape, we can implement the clean hidden left
exchange, with no uncontrolled phase or work. At clean
isometry error $\delta$ this takes
$O(\alpha^{-1}\log(2/\delta))$ calls to $B$ or its adjoint and
$\widetilde O(n\alpha^{-1})$ other gates. The same claim holds
with a reference entangled with the inputs. In particular, a
quasilinear circuit with $\alpha^{-1}=\mathrm{polylog}(n)$ and the
quasilinear [matching action](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
would suffice for the unrestricted two-index transform. The
matching action is used only to read the resulting physical carrier.

**Cost of the experiment.** Given $\lambda$, prepare
$D^{-1/2}\sum_g\chi^\lambda(g)|g\rangle$ by the
[character transform and class expansion](word-roof.md).
To produce a cycle of $r$ factors from $g$, choose $r-1$ uniform
permutations and determine the remaining one by the product
constraint. Inversion is free up to sorting and the product recovers
$g$ for cleanup. Two cycles of length two give $U_\lambda$.
One cycle of length four gives $V_\lambda$. Thus preparation and
the inverse test cost $\widetilde O(n)$ under the character result.
This also explains the normalization in (1). The actual compiler
below never needs the challenge, the target, or their preparation
circuits to perform the exchange.

## 2. Why four independent random translations suffice

Use the real Young convention
$b_{ij}(g)=\sqrt{d/D}\,\rho_\lambda(g)_{ij}$ and suppress
$\lambda$ on these vectors. Write $\Pi_\lambda$ for projection
onto their span. Write $S_\lambda$ for the map
$$
     b_{ij}\otimes b_{kl}\longmapsto b_{kj}\otimes b_{il},
$$
extended by zero off $\Pi_\lambda\otimes\Pi_\lambda$. Regard (1)
as matrices with live rows and reference columns. Then
$$
 U_\lambda=\frac{\Pi_\lambda\otimes\Pi_\lambda}{d^2},
 \qquad V_\lambda=\frac{S_\lambda}{d^2}.                       \tag{3}
$$
Indeed the entry of $S_\lambda$ is the sum of
$b_{kj}(a)b_{il}(b)b_{ij}(x)b_{kl}(y)$ over $i,j,k,l$. The
contraction is $(d/D)^2$ times the trace of
$\rho_\lambda(a x^{-1}b y^{-1})$. The two separate traces for
$U_\lambda$ follow by contracting the identical indices on each
register. Equivalently (1) gives the normalized Choi vectors of
the identity and exchange on this sector.

Let $L_g|x\rangle=|gx\rangle$ and $R_h|x\rangle=|xh^{-1}\rangle$.
Prepare four independent uniform keys $g,h,r,s$. Before $B$ apply
$A=L_gR_r\otimes L_hR_s$. After $B$ undo
$A'=L_hR_r\otimes L_gR_s$, leaving $Z$ alone. Undo the uniform
key preparation and test for four blanks. The successful block is
$$
      T=\mathbb E_{g,h,r,s}\left[(A'^\dagger\otimes I_Z)BA\right]
       =\sum_\lambda S_\lambda\otimes|v_\lambda\rangle .        \tag{4}
$$

To see this, the average is the orthogonal projection of each work
component of $B$ onto the intertwiners between two actions of $G^4$.
The input pair of shapes $(\lambda,\mu)$ carries the irreducible
type $(\lambda,\mu,\lambda,\mu)$ in key order. Output shapes
$(\sigma,\tau)$ carry $(\tau,\sigma,\sigma,\tau)$. These types
agree precisely when all four shapes coincide. Each common type
occurs once before adding the work, and $S_\lambda$ spans its
intertwiners. For a work component $B_z$ the projection coefficient
is $\operatorname{Tr}(S_\lambda^\dagger B_z)/d^4$. By (3) it is
exactly $\langle z|v_\lambda\rangle$. Thus the projection removes
arbitrary coherent errors even when $B$ has no covariance at all.
Both right keys matter here. They rule out uncontrolled maps on
the second indices.

In particular $T^\dagger T=\sum_\lambda p_\lambda
  (\Pi_\lambda\otimes\Pi_\lambda)$. This is the step from **one
scalar test per shape** to a worst-case guarantee. The singular
values are flat within each full $d^4$-dimensional sector.
No uniform success statement is made for averaging the test over
shapes.

## 3. Amplification and the output convention

Use the [two phases of angle $\pi/3$](../reductions/endpoint-gauge.md#1-right-translation-fills-the-missing-multiplicities)
on the clean input and successful output subspaces. The latter
checks only the keys and live validity, never $Z$. With
$z=e^{i\pi/3}$ each iteration replaces the successful block by
$(2z-1)T+(z-1)^2TT^\dagger T$. On each shape this preserves the
direction of $v_\lambda$ up to a phase and cubes the failure
probability. After $j$ iterations the failure probability is at
most $e^{-\alpha 3^j}$ on the equal-shape subspace. Choosing
$3^j=O(\alpha^{-1}\log(2/\delta))$ sufficiently large gives norm
error at most $\delta$ including the failure registers. The ideal
map is $S_\lambda$ with a unit spectator $u_\lambda$ absorbing
every phase. Keep this entire spectator for now. Testing the blank work at
the input uses at most a linear number of gates in the touched
workspace of $B$, included in its call cost. Sorted translations
and uniform key preparations cost $\widetilde O(n)$ per call.
Ordinary implementation errors telescope over the actual gates.

**Cleaning the exchange itself.** Split the first outgoing
permutation coherently as $|g\rangle\mapsto
D^{-1/2}\sum_h|h g^{-1},h\rangle$. On $b_{ij}$ this gives
$d^{-1/2}\sum_k b_{ki}\otimes b_{kj}$ by matrix multiplication.
This whole image is fixed by the left exchange. Apply the adjoint
of the amplified trial to this split pair and $u_\lambda$.
It consumes the spectator, even with an unknown phase, and leaves
the split pair unchanged. Reverse the split. The two uses of the
amplified trial cost at most twice the norm error since the
second comparison is on its ideal image. This cleanup uses no
character transform, shape estimate or tableau preparation.

For completeness, use the product split
$|g\rangle\mapsto D^{-1/2}\sum_h|gh^{-1},h\rangle$. On $b_{ij}$
it produces $d^{-1/2}\sum_k b_{ik}\otimes b_{kj}$. The amplified
exchange gives the character state times $b_{ij}$ and $u_\lambda$.
The character transform exposes the shape. With that shape retained,
the [fixed matching construction](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
supplies
$$
  D_\lambda|i\rangle
     =D^{-1/2}\sum_g \rho_\lambda(g^{-1})|i\rangle|g\rangle
     =d^{-1/2}\sum_k |k\rangle b_{ik}.
$$
Prepare this for a fixed $i_0$ and exchange its physical left index
with the left index of $b_{ij}$. Undoing $D_\lambda$ now gives
$$
   |\lambda,i\rangle \otimes b_{i_0 j}
                  \otimes u_\lambda\otimes u_\lambda .         \tag{5}
$$
The last three factors form an isometry on $j$ alone at fixed
shape. The [signed-seed cleanup](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
uses this map and its adjoint four times and cancels all phases.
It also removes the trial's work. Conversely, a full QFT gives a
perfect trial by transforming twice, exchanging equal-shape left
indices and inverting, with any unitary extension on unequal
shapes. It gives the matching action by left translation between
an inverse and forward transform.

## 4. An encoder with no tableau readout

Let $E$ be any reversible circuit from one physical permutation to
two banks $C,D'$ of qubits, including every work qubit in one bank
or the other. No shape label is supplied. For analysis define
$$
 |\Psi_\lambda\rangle
    =\frac{1}{d}\sum_{ij} E|b_{ij}\rangle
                         |i\rangle_L |j\rangle_R,
 \qquad \rho_\lambda^{CL}
    =\operatorname{Tr}_{D'R}|\Psi_\lambda\rangle
                                  \langle\Psi_\lambda| .
$$
Here $L,R$ are abstract reference systems. The physical circuit
never prepares them. A sufficient condition for the exchange is
$$
   \min_\lambda\operatorname{Tr}\big[(\rho_\lambda^{CL})^2\big]
                     \ge \beta,\qquad \beta^{-1}=\mathrm{polylog}(n).
                                                               \tag{6}
$$
Indeed apply $E$ to each of the two live registers in (1), swap
their $C$ banks, then reverse both encoders. Take the component
with encoder work clean and live outputs valid. In (2) the amplitude
of that component is exactly
$$
 \langle\Psi_\lambda|^{\otimes2}
       \operatorname{SWAP}_{C}\operatorname{SWAP}_{L}
          |\Psi_\lambda\rangle^{\otimes2}
       =\operatorname{Tr}\big[(\rho_\lambda^{CL})^2\big].
$$
For the first equality with the test amplitude, (3) identifies the
target with a swap of the **reference** left indices in two copies
of the input. This uses reality of the Young basis. The second
equality follows by tracing out the unswapped factors and contracting
the two copies against the swap. Invalid outputs can be flagged
and routed reversibly to work. Thus $p_\lambda\ge\beta^2$.
We need no guarantee on the reverse encoder off its image.

Equivalently reshape the normalized matrix $E|_{\lambda}/d$ with
row index $(C,i)$ and column index $(D',j)$. Its squared singular
values $w_a$ sum to one. The purity is $\sum_a w_a^2$, between
$(\max_a w_a)^2$ and $\max_a w_a$. A single inverse-polylogarithmic
weight suffices, even when the other weights have very large
total mass. The two unknown singular vectors need never be found.
In particular an exact product encoder can apply unrelated
arbitrary unitaries to its two outputs and still pass with certainty.

**Positive amplitude permits a clean exchange.** Keep only the
clean component of the trial when applying (4). Its averaged
corner is Hermitian, with eigenvalues $\pm q_\lambda$ on the
exchange eigenspaces at equal shape, where
$q_\lambda=\operatorname{Tr}[(\rho_\lambda^{CL})^2]\ge\beta$.
Taking its sign therefore gives the exact exchange on the promise
with no shape phase. This costs
$O(\beta^{-1}\log(2/\delta))$ circuit calls at error $\delta$.

Here is a direct implementation of that sign. If $U$ realizes the
averaged corner, replace it by the involution
$J=|1\rangle\langle0|\otimes U+|0\rangle\langle1|\otimes U^\dagger$.
Include $|+\rangle$ on the added qubit in the clean space $P$.
The compression $PJP$ is unchanged there. For an eigenvector
$w$ of this compression with eigenvalue $t$, the product
$(2P-I)J$ preserves the span of $w,Jw$ and its eigenphases have
cosine $t$. This follows from the images $2tw-Jw$ and $w$,
respectively, including the one-dimensional endpoints.
Estimate phase to error at most $\beta/2$ with constant success
above one half using $O(1/\beta)$ controlled powers counted in
single steps. Repeat on fresh registers and use a reversible
majority of the cosine signs. With $O(\log(2/\delta))$ repetitions
the wrong-sign weight is at most $\delta^2/4$. Apply the majority
sign and reverse the estimation. On each walk eigenvector the
error including work is at most $\delta$, hence the same on the
whole promised space by orthogonality. The two walk phases carry
the same required sign. No phase estimate of an unequal shape
is used in the guarantee.

There is also a converse **without the matching action**. Use (4)
and the first part of §3 to expose the shape while retaining
$b_{ij}$. Prepare a [signed orbit](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
$b_{r c}$ for its fixed row and column tableaux. A second exchange
leaves $b_{i c}$ and $b_{r j}$ in separate registers. Allocate the
shape and both spectators to the first bank. On each shape this
has purity one in the ideal limit, and constant purity at small
constant circuit error by the two-copy formula. Under the character
preparation result the weak test, the encoder condition (6), and
exchange with a shape spectator are therefore equivalent at the
quasilinear threshold. The separate task of choosing the ordinary
Young basis remains.

## 5. What the circuit must actually do

There is an accessible scalar diagnostic in the group basis. For
each pair of physical inputs define the work vector
$B_{ab,xy}=(\langle a,b|\otimes I_Z)B|x,y\rangle$. Then
$$
   v_\lambda=\frac{1}{d^2 D^2}
     \sum_{a,b,x,y}\chi^\lambda(a x^{-1}b y^{-1}) B_{ab,xy}.   \tag{7}
$$
This tests the **relative output and input products**. Knowledge
of the cycle type of an output alone does not evaluate it.

For example suppose there are at most $K$ live output pairs per
computational input pair, allowing arbitrary work. Since
$|\chi^\lambda|\le d$ and $\sum_{a,b}\|B_{ab,xy}\|^2\le 1$,
Cauchy gives
$$
                   p_\lambda\le K/d^2.                        \tag{8}
$$
Identity attains the $K=1$ bound at every shape. Some shape has
$d^2\ge n!/2^{n-1}$ since the dimension squares sum to $n!$ and
the number of partitions is at most $2^{n-1}$. Thus a
polylogarithmic inverse success
probability requires factorial-scale **support** in this basis.
A reversible classical mixing of the two live permutations and
diagonal phases cannot pass the test. Quasilinear circuits can
have factorial support by uniform preparation, so this is a
restriction on the form of a proposal only.

For (6) this rules out every classical reversible encoder, even
with arbitrary phases on its columns. Swapping one bank and
undoing both encodings still has at most one clean output per
input pair. Therefore its purity is at most $1/d$. The same
bound survives arbitrary separate unitaries within each bank
after the classical encoding since they commute with the bank
swap on two copies.

There is a second useful obstruction, even for dense candidates.
A product of two contractions on the two permutation registers
has normalized exchange overlap at most $1/d$. Restrict both
registers to this shape. Trace each factor over its right index
and divide by $d$ to get contractions $C_1,C_2$ on the left
indices. The overlap is $\operatorname{Tr}(C_1 C_2)/d^2$.
This extends by the triangle inequality to a sum of such products
with the sum of absolute weights divided by $d$. The same bound
holds for work-vector coefficients by taking their norms in the
sum. This sharpens the
[local-product obstruction](word-roof.md#what-is-still-missing-in-the-exchange)
to the weak test itself.

A concrete search problem is therefore to find an interacting,
dense circuit that biases (7) simultaneously on all shapes.
The bias need not have a specified sign, and most of the state
can miss the target. This leaves both the construction of that
bias and the ordinary matching gate open.

The [dense calculations](../../../experiments/frame_resource.py)
and [tests](../../../tests/test_frame_resource.py) compare (1) to
independent Young matrices through $S_4$. At $S_3$ they average a
complex trial by physical row and column permutations, check the
entire matrix including unequal shapes, verify the failure
probability after two amplifications, and run the two spectator
registers through the full cleanup. They also check the purity
formula on rectangular complex encoders, classical encoders with
bankwise mixing, and exact product encoders in unknown bases.
