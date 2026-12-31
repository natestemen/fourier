# A sparse horizontal word through a dense vertical pass

Consider one [open signed growth rectangle](open-window.md), possibly
in the complementary encoding. Both axes have $O(t)$ runs, all
shapes fit a frame of side $O(K)$, $t=\lceil K^{1-\gamma}\rceil$,
$0<\gamma<1/8$ and $B=K/t$. The full V lengths may all be of
order $K$. Suppose the **sum** of the full H lengths, including
pending partners, has a public cap
$$
              D=O(t^2/B^{3\eta}),\qquad 0<\eta\le1/2 .
$$
Then a proposed bounded-arity circuit for the entire pass in
either direction costs
$$
                    \widetilde O(Kt^2/B^\eta).                 \tag{1}
$$
The direct mixed-cell count is $\widetilde O(Kt^2)$. The saving
here uses a change of basis on the sparse H axis alone. It
uses the existing signed circuits, controlled actions and
three-halves transform. It does not require physical Bell states
or highest-weight resets. As usual the estimate is for clean
error with references. An equivalent second sufficient condition
is that all H carriers have first row $O(t/B^{2\eta})$, since at
most $O(t)$ H runs occur. Under this condition the looser cap
$D=O(t^2/B^{2\eta})$ suffices.

## 1. Keep the V runs in order

Set $l=\lceil t/B^\eta\rceil$, $s=\lceil t/B^{2\eta}\rceil$.
Expand and save the H carrier on the entire rectangle using
[the open cut action](band-grid.md#action-of-a-whole-band-at-a-cut).
Reseed in row reading, including all pending partners. At that cut
the opposite V runs keep their signed characters. For example
in the singleton H description of a V strip the pending partners
are distinct H positions, so acting on them requires their
permutation parity when putting them back into increasing order.
Equivalently use the full normalized shuffles on both axes
at this outer interface. The actions commute with each original
V signed projector. Restore the exposed H index on the opposite
side. These operations work on every copy by the cut intertwiner.

The H carrier has height $O(t)$ by repeated horizontal Pieri on
the original H runs. Split its row-reading index after $l$ rows
(or at the end if shorter). The first band takes at most $l$
H runs and costs $\widetilde O(Ktl)$ by direct cells.
The remaining complete rows are a straight carrier of width
at most $D/l=O(s)$. This is the
[complete-row property](band-grid.md#1-why-complete-rows-are-useful).
When the width condition is given directly, omit the first
band and take all H rows in the second band.

Process the second band in consecutive V windows of at most $s$
runs. At each boundary of these windows the H band has common
reach. The action on the **full** H band is still supported on
the same straight carrier, by intertwining. Conditioning on
fixed pending positions and passing to the active letters can
only give constituents inside its restriction. In particular,
active first rows are still $O(s)$. Indeed the subgroup on the
unmatched positions acts there by the ordinary Young action on
the active word, and the assignment projector commutes with
that subgroup. This also holds in the compressed coordinates
by taking the canonical slice of the normalized signed shuffles,
as in [the virtual exchange](grid-fuse.md#1-turn-only-the-real-word-at-a-virtual-exchange).
It applies to the active H word immediately before as well as
after the local rectangle. Assignments beyond that rectangle
remain spectators. In particular the estimate does not require
a coherent test of a representation label of every active edge.

The unit of work below is a window, with the *original* V
lengths and no V carrier extraction. Local margins exclude any
later matches, whose bits are still available. The two active
capacities are $O(Ks)$ and $O(ts)$ respectively. Even a scan
of all $O(K^2)$ exterior records per window fits (1).

## 2. Round only for a window

Use [the four-map H attachment](open-round.md#1-the-boundary-identity).
Round the southwest column heights down to multiples of a power
of two $L\asymp t$. Restore their digits with the binary chain.
The two sweeps of the auxiliary H list use the at most $s$ real
V runs. To exchange the real and virtual H lists at either cut,
turn **only the active real H word** to a column-reading index,
cross by mixed ribbons and restore its old index. This takes
$O(s)$ V runs too, by the active restriction above. The inverse
auxiliary sweep leaves the real active H word untouched before
the first exchange. The last exchange can be analyzed from
the prescribed restored output. Move the pending lists and
apply the sign $(-1)^{\sum_i z_{Ai}z_{Bi}}$ for exchanging the
two hit counts in each negative row, as in the attachment
identity.

Put $m=C Ks$ for a sufficiently large constant $C$. Use the
[bounded-frame corner estimate](boxed.md#1-rounding-a-bounded-side).
At binary scale $z$ the prescribed virtual prefix has $O(K/z)$
plateaus. Every actual vertex there is within $O(m)$ edits of
that reference, by the [moving vertex calculation](grid-fuse.md#2-corner-costs-along-the-virtual-chain).
In particular we charge all $O(Ks)$ edits from the V window
**even during the first H exchange**. Charging just the short H
word there would be unjustified. In the middle grid the same
estimate holds at the coarse scale $L$. Thus
$$
       C_z=O(K/z+\sqrt{mK/z}),\qquad
       C_L=O(K\sqrt{s/t}),\qquad
       \sum_z z C_z=\widetilde O(K\sqrt{st}).
$$
There are $O(st)$ ordinary crossings at the middle scale.
All auxiliary sweeps and both exchanges move $O(s)$ runs
across the binary levels. Their combined cost per window,
including the moving registers, is therefore
$$
       \widetilde O\left(st C_L+s\sum_z z C_z\right)
               =\widetilde O(Ks\sqrt{st}).
$$
A constant number of turns on the active H word add
$\widetilde O(K^{1/3}(ts)^{4/3}+(ts)^{3/2}+K^2)$ by the
[boxed action](boxed.md). The total active capacity for a turn
is $O(ts)$, regardless of the virtual word length. Every real
vertex and true peak is in the required frame. As in the boxed
proof, the first turn sees the real word unchanged by the
inverse auxiliary sweep, and the last turn can be bounded
backwards from the restored output. The initial extraction
and final restoration of the full H index fit the same cost
with the same capacity. Expanding the opposite signed shuffles
at that outer interface fits the $K^2$ allowance by
[fast strip conversion](../induction/strip-fast.md).

Summing over $O(t/s)$ windows gives
$$
 \widetilde O\left(Kt\sqrt{st}
                 +(t/s)K^{1/3}(ts)^{4/3}
                 +(t/s)K^2\right).
$$
The middle term divided by $Kt^2$ is
$O(B^{-2/3-2\eta/3})$. The layout ratio is
$O(B^{2+2\eta}/K)$. Both fit (1), as do the first band and
the first term. All controls use public caps, restoring the
actual layouts by reversible joins. The argument applies to
adjoints on the corresponding images, or to arbitrary inputs
on either side with the mass promise. Divide error by a
polynomial in $K$ and telescope at ideal intermediates.

## 3. Limitation for repeatedly reversing paths

In the [balanced staircase](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities)
the first H word after open complementation has exactly $t$
runs of $t$ holes in the natural frame. In fact its word adds
a translated $t$ by $t$ square. The width and mass assumptions
for positive $\eta$ both fail. At $\eta=0$ the virtual
exchange costs the entire direct allowance. A circuit that
uses (1) over many reversed passes needs to enforce a
strictly smaller mass or width while charging for that change.
No positive saving on the unrestricted transform is claimed.

The [scale checks](../../../tests/test_pass_fusion.py) verify
the displayed powers. The underlying virtual cancellation and
the signs on both open cuts are tested by the
[full-column checks](../../../tests/test_open_round.py).
