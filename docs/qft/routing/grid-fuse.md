# Moving a virtual chain without expanding it

Use the [open rectangle](open-round.md) conventions with arbitrary
old chains, pending hits and an ambient area cap $N=K^2$. Let
$1\le J\le H\le N$ be public bounds on the sums of the *full*
run lengths on the two axes, after removing exterior positions.
A hit counts on both axes. Allow either sparse singleton storage or
signed chains and a table, with $O(N)$ input records. Empty axes
need only layout work. Under the existing circuit hypotheses the
following is a proposed bound in either direction:
$$
 \widetilde O\left(N+
 K H\left[(J/N)^{1/5}+\left(J^2/(NH)\right)^{1/6}\right]\right).
                                                               \tag{1}
$$
Tildes absorb fixed powers of $\log((N+2)/\epsilon)$ for clean
operator error on the input space, with arbitrary references.
Only bounded-arity gates and reversible sorted access are used.

* For both axes capped at $D$ this gives
  $\widetilde O(N+KD(D/N)^{1/6})$, improving the $1/12$ power
  in [the previous construction](open-round.md).
  At $D=K^{3/2}$ the charge drops from $K^{59/24}$ to $K^{29/12}$
  up to logs.
* For $H=N$ the saving becomes $(J/N)^{1/5}$ in place of
  $(J/N)^{1/6}$. For $J\le K^{3/4}$ a separate singleton schedule
  in §4 uses $\widetilde O(N+HJ)$ on an ordinary frontier.
* At $H=J=N$ the charge remains $\widetilde O(K^3)$.
  The construction improves open subproblems. It does not lower
  the unrestricted QFT exponent.

## 1. Turn only the real word at a virtual exchange

Consider an encounter of chunks of capacities $m,J$ with
$K\le m\le N$ and $J\le m$. Save both carriers and use
[complete row bands](band-grid.md#1-why-complete-rows-are-useful).
Each band has a fixed straight representation $\lambda$ given by its
rows in the saved carrier. This is a statement about its entire
group action, including all pending positions. Choose opposite
signs at a band pair.

Use the [four maps of the open boundary identity](open-round.md#1-the-boundary-identity).
In one orientation the virtual list $A$ consists of horizontal
strips, the real band $B$ is horizontal and the other band is
vertical. The four maps undo the virtual sweep, swap $A,B$ on
the input cut, process $B$ and then $A$, and swap back on the
output. The two swaps are same-sign stable exchanges. The first
moves the pending columns with their runs and pays the phase
$(-1)^{\sum_i z_{Ai}z_{Bi}}$ from the two pending counts per
vertical run. Preserve this phase. The reflected construction
attaches a vertical list and has positive pending phase. It works
with either real axis chosen for $B$.

The following procedure implements the **active word part** of
each swap. The first swap acts on the two exposed old words.
The last acts on the words with all local hits processed.

1. Leave $A$ in signed strip coordinates. Expand only the real
   word into ordinary letters, retaining the appropriate masks
   and margins. Save the representation index and shape $\nu$ of
   this active real word and replace its index with column reading
   for horizontal $A$, row reading for vertical $A$.
2. Compress this new seed into signed runs. Stably exchange the two
   lists by [mixed ribbon exchanges](../induction/routing.md#local-cost-of-a-mixed-exchange)
   alone. Each circuit acts on adjacent runs, with the real runs
   crossing the virtual list one at a time.
3. Expand the turned real runs. Restore the saved active index at
   the new position and compress back into the original real run
   coordinates. The opposite swap uses the adjoint schedule.

The only extractions in these three steps are on the active real
word. In particular a same-sign cell with several pending matches
never has to be compiled. Here are the two support checks needed
for this procedure.

**Run count after turning.** Fix a full assignment of holes,
including all exterior matches and the internal pending endpoints
of $B$. The subgroup permuting the remaining real slots fixes that
assignment and acts on the active word by the ordinary skew action,
by the [rank formula](band-grid.md#action-of-a-whole-band-at-a-cut).
The projection onto the assignment commutes with this subgroup.
It can only leave constituents in the restriction of $[\lambda]$.
Conjugate the surviving positions to an initial interval and
restrict the Young basis by holding its later entries fixed.
Every resulting $\nu$ is a subdiagram of $\lambda$. This does
not require that the remaining positions be consecutive.

In compressed coordinates the same support conclusion applies.
For a fixed table, take the canonical positions for old slots and
pending partners in each run. The active word there is the
normalized signed word up to a nonzero scalar, by the
[shuffle factorization](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary).
The canonical slice already has the restriction property. The
other choices of positions transport it by the same rank convention.
Before the first swap the inverse virtual sweep acts away from
$B$ and preserves its active word and assignments. For the last
swap one can start from the prescribed restored output and argue
backwards. Thus if the original band has at most $u$ rows and $v$
columns, at most $v$ turned vertical runs or $u$ turned horizontal
runs suffice, even on the first swap with holes. A circuit may
flag excess runs reversibly on other inputs. The flag is zero on
the ideal trajectory.

**Restoring the index.** The stable exchange preserves the order
of the letters inside $B$. It intertwines the ordinary subgroup
actions on those letters at the old and new positions, with the
same rank order. It also intertwines the character of each
virtual run. Consequently the [carrier transfer](band-routing.md#1-interfaces-and-reseeding)
followed by the mixed exchanges and inverse transfer implements
the desired exchange on every copy of every active irrep.
This argument allows the endpoints of the real word to change.
No initial active shape, index or old subset is retained after
the swap. The original pending phase is computed from the
unchanged counts during the first exchange.

## 2. Corner costs along the virtual chain

Let $\sqrt m\le C\le K$ be a public target selected in §3.
Put $W=N/C$ and take $G$ a power of two comparable to $Nm/C^3$,
at least two. Up to constants,
$$
       1\le G\le W,\qquad W/G\asymp C^2/m .
$$
Round the southwest column heights down to multiples of $G$,
or the northeast row lengths in the reflected construction.
Restore their bits by the [binary virtual chain](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint).
At scale $t=G/2,G/4,\ldots,1$ there are $t$ strips. After $j$ steps
of that level an original height $h$ has become
$2t\lfloor h/(2t)\rfloor+j(\lfloor h/t\rfloor\bmod 2)$.
These are partitions throughout, since in a common plateau
the higher entries are selected first. A single virtual strip
may be very long.

Write $\Lambda_i$ for the prescribed virtual shape after $i$
strips. Every relevant vertex at index $i$ is within $O(m)$
cells in symmetric difference of $\Lambda_i$.

* With $A$ horizontal, undo the virtual sweep one real row at
  a time from bottom to top, within each row from right to left.
  For $A$ vertical transpose this schedule. Each new northwest
  vertex has the same virtual index $i$ as the southwest
  control of its cell. They differ by a real strip of length at
  most the full real run length. Induction from the prescribed
  edge gives the sum of the real lengths crossed so far, at
  most $m$, as a distance bound. The forward virtual sweep
  uses the reverse order.
* In the input exchange, turning the real word fixes both its
  endpoints and all virtual increments. As successive real runs
  cross the list, a vertex with $i$ virtual runs before it moves
  by at most the length of the crossing real run. This follows
  by comparing the two corners separated by that run at the
  same virtual index. The total change is at most $m$.
* In the middle grid start from the coarse rounded endpoint
  and follow the real axes, whose combined length is at most
  $2m$. This uses index zero.
* At the output the boundary identity restores the prescribed
  seed exactly. Work back through the final exchange and then
  through the last virtual sweep. The same distance estimates
  apply, allowing the displacement from the real word in
  addition to that from the other real axis. This bounds the
  actual ideal prefixes, including any cancellations among
  histories.

At most $O(C)$ original columns have height above $W$. The other
columns at a level $t$ have $O(1+W/t)$ plateaus including zero.
On each plateau $d$ distinct new values require at least
$\lfloor d^2/4\rfloor$ edits. Summing by Cauchy–Schwarz gives
the corner cap
$$
 C_t=O\left(C+W/t+\sqrt{mW/t}\right),\qquad
 \sum_t t C_t=\widetilde O(GC+W+\sqrt{mWG})
              =\widetilde O(GC).                              \tag{2}
$$
Here $W\lesssim GC$ follows from $m\ge K\ge C$.
At index zero the cap is $O(C)$ since $W/G\asymp C^2/m\le C$.
The zero plateau covers new columns. The same bounds hold
after transposition.

A mixed grid cell or a mixed ribbon at level $t$ therefore
costs $\widetilde O(C_t)$. A strip between adjacent shapes
has this many interval records, and neighboring level caps
are comparable. Keep the virtual slots at their own level
capacities. As a real run moves, transfer its changing record
list between the adjacent capacities by reversible routing.
As in [the binary sweep](skew-uniform.md#102-coherent-support-through-the-sweep),
a constant enlargement covers the local candidates. Any
compression overflow can stay on scratch wires that are zero
on the ideal state. The mixed ribbons need only the two
interval lists, including the changes in direction and the
two ends of each component.

For the inverse grid sweep store the old horizontal shape path
in slots $0,\ldots,G-1$ of the corresponding virtual capacities.
At the start of a real row obtain the new rightmost vertex from
the old right edge. For column $i$ read the southwest and
southeast vertices in slots $i-1,i$, and the moving northeast
vertex. The inverse cell consumes the southeast vertex and
produces the northwest vertex and the pending hit. Put the
northeast vertex into slot $i$ and carry the northwest vertex
to the next cell. At the left edge transfer the old slot zero
to the new vertical boundary and store the last moving vertex
in slot zero. Each real row pays once for the endpoint
conversions. The forward sweep reverses these register moves
and consumes hits. The middle sweep uses the same local
schedule at uniform capacity $O(C)$. In particular no cell
scans the rest of the frontier.

The virtual seed is initialized by scanning
the original $O(K)$ corner list once per bit and copying the
selected plateaus at known shifts, in $\widetilde O(K+GC)$.
No operation iterates over the individual virtual letters.

If $p$ is the number of real runs opposite $B$, $q$ the original
number for $B$, and $u$ its turned count, the four maps cost
$$
       \widetilde O\left(Cpq+GC(p+u)+N^{1/4}m^{5/4}\right).
                                                               \tag{3}
$$
The first term includes lists of $C$ intervals per middle edge
and its internal hits. The second covers both virtual sweeps,
the two exchanges, the virtual hit table and the count phase.
The real outer endpoints of the virtual sweeps and turned
exchanges can each use $O(K)$ records since $GC\gtrsim K$.
Use increment lists for the original $q$ runs, with no separate
ambient shape per run outside the middle sweep. For all real
signed conversions sort by length, use harmonic capacity $m/i$
at rank $i$ and undo the layout by sorted joins. The
[signed strip circuit](../induction/strip-fast.md) costs
$\widetilde O(m)$ for these conversions and fits the last term.
The latter includes a bounded number of full transforms
$F(m)$ and [ordinary controlled actions](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
on at most $m$ real letters, with endpoint padding in ambient
$O(N)$. Zero actual runs use the same public slots.

## 3. Choosing the orientation and chunk size

For dyadic complete-row scales $v,v'$ write
$x=v/\sqrt m$, $y=v'/\sqrt J$ and $z=\min(x/y,y/x)$.
Use the orientation minimizing the product of public run
bounds. Thus $pq\le\sqrt{mJ}\,z$. Either choice of which band
to turn in §1 is possible for this same orientation.
Attaching the virtual list on the vertical side gives two
horizontal real counts during the virtual sweeps and exchanges,
and conversely. So we can enforce
$$
 p+u\le\min\left(\sqrt m\,x+\sqrt J\,y,
                  \sqrt m/x+\sqrt J/y\right)
       \le 2\sqrt m/\sqrt z.
$$
For the last inequality, if $xy\le1$ use the first bound,
otherwise the second. These are public choices.

Put $r=\sqrt{J/m}$ and
$y_0=(\sqrt{m/N}/(r z^{3/2}))^{1/3}$.
If $y_0<1$, take $C=K y_0\ge\sqrt m$ up to integer rounding.
Dividing the first two terms of (3) by $Km$ gives, up to constants,
$$
 r z y_0+\sqrt{m/N}\,y_0^{-2}z^{-1/2}
       =2(m/N)^{1/6} r^{2/3}\sqrt z .
$$
If $y_0\ge1$, skip both virtual sweeps and exchanges and use
the ordinary grid at cost $Kpq$. Its ratio $rz$ is at most
$(m/N)^{1/6} r^{2/3}\sqrt z$ by the same choice of $y_0$.
Thus one chunk encounter costs at most
$$
 \widetilde O\left(Km\left[(m/N)^{1/4}
                          +(J^2/(Nm))^{1/6}\right]\right).
                                                               \tag{4}
$$

When $H\ge K$ and $J\ge K^{3/4}$ use
$m=\min(H,\lceil N^{1/5}J^{4/5}\rceil)$. Then $m\ge K,J$.
Take consecutive chunks on the long axis, crossing the short
axis once per chunk. Follow the [local storage and moving endpoint schedule](open-round.md#6-an-alternative-bound-for-unequal-axes):
store all pending partners by short slot, and the long flat
flags by long chunk. A reseeding accesses the current chunk
and short list only. The exterior assignments recover the
inactive slots. The next moving endpoint is computed from the
new short word, and the old endpoint erased using the new
long chunk. This adds $\widetilde O(m+K)$ per encounter.
There are polylogarithmically many band pairs per encounter,
and a constant number of extractions per band pair. The
initial and final layout and real signed conversions cost
$\widetilde O(N+H)$ by the same harmonic layout and
[strip preparation](../induction/strip-fast.md). Multiplying (4) by $O(H/m)$
gives (1). For $H<K$ enlarge both caps to $K$ and use a
single encounter, which fits $\widetilde O(N)$.

## 4. An open singleton crossing for very short axes

For $J<K^{3/4}$ and $H\ge K$, process the short singletons
in order. For each one compact away all long slots paired
to future short slots. Those exterior assignments are
spectators. The following extension of [the time-cut induction](../induction/time-cuts.md)
costs $\widetilde O(K+H)$ per singleton. It also gives a
standalone bound $\widetilde O(N+HJ)$ for both ordinary
and signed frontiers, including the two
[strip conversions](../induction/strip-fast.md) at the outer
boundaries.

Let $d$ long slots remain. Write $S$ for the northeast
endpoint and $R$ for the southwest endpoint, so
$|R|=|S|+d-1$. If $S\nsubseteq R$ the old short box lies
outside $R$. It passes all long steps by unit detours.
This includes $d=0$. Otherwise use time vertices
$t=0,\ldots,d-1$ with a current length-$(d-1)$ skew word
$w:S\to R$. At that vertex use the ordinary one-box matrix
of $S+w[:t]$.

* A hit at long slot $i$ starts in the star column at $t=i-1$
  on the remaining long word.
* An initial old short box of content $x$ has long word
  $g\,x\,b$ from $S-\square_x$ to $R$, split at the first
  occurrence of $x$. Such an occurrence exists because
  $S\subseteq R$. After $|g|$ unit detours start at
  $t=|g|$, $w=g b$, in the removable column $x$.
  The box is removable there and $g$ has no copy of $x$.
  Conversely, if a removable column has no earlier occurrence,
  its box is in $S$, still removable there, and has no
  dependent box in the earlier prefix. It recovers this input.

These two sets are exactly the external input columns.
The internal swaps of the time-cut recursion enter the
remaining columns, whose content occurs in the prefix.
Their first-occurrence and last-occurrence bijection is
unchanged on the skew word. A terminal coordinate inserts its
content at time $t$ in $w$ and gives the output path from
$S$ to $R+\square$. The difference from $R$ and last
occurrence again recover the coordinate. The detours, masks,
and endpoint conversions are therefore reversible without a
retained case bit.

Implement the initial conversion on a superposition of both
types by one ordinary mixed one-box transform on the current
shape, costing $\widetilde O(K)$ after sorting. At the root
include all $O(K)$ addable and removable contents of $S$
in the marks, in addition to the $O(H)$ actual skew letters.
This makes the occupied root leaves singletons. Compute the
initial orders and regular logs by the same
[batched log potentials](../induction/time-cuts.md#3-moving-the-summary-without-reading-the-distant-rows),
with unit charges of opposite signs for the zeros and poles
of $f_S$. Coarsen to the ordinary child marks immediately.
The extra marks and the full shape scan are paid once at
the root. Pad the public time tree to $H$, intersecting its
intervals with $[0,d)$ and omitting inactive letters from
the marks. The endpoint sizes fix $d$ during this call.
The remaining work per tree level is $\widetilde O(H)$.
Reconstruct and clear moving endpoint data as in §3, now
scanning the long side once per short singleton. The resulting
$HJ$ term fits (1) because $J\le K(J/N)^{1/5}$ in this range.

## 5. Scope of the checks

Use the existing precision and clean workspace prescriptions
of each invoked circuit, with inverse-polynomial shares of
$\epsilon$ and a hybrid on ideal prefixes. The new steps put
no amplification around a recursive action. All calls use the
already established cost envelopes as hypotheses. This is a
circuit construction under those hypotheses, without a new
simultaneous recurrence.

[The dense checks](../../../tests/test_grid_fuse.py) compare
one-sided extraction with literal skew Young matrices, substitute
it into both exchanges of an open grid in both orientations,
test restriction on nonconsecutive slots, compare the external
column schedule with the ordinary grid, and check the charge
inequalities. They do not compile finite-precision circuits.

For a dense $K$-by-$K$ grid of full margins of order $K$,
a tile of side $s$ may still have both axes of length $Ks$.
Even ignoring the additive cost, using (1) independently on
all such tiles gives a budget of order
$K^3(K/s)^{5/6}$ up to logs. Further savings would have to
avoid charging the long edges repeatedly or accelerate the
fully active encounter itself.
