# Counting two-qubit gates from Young Fourier light cones

Write $w=\lceil\log_2(n+1)\rceil$ and $N=nw$. All logarithms are base
two. Use the [manuscript](../hexagon/main.tex) transform
$$
 F|g\rangle=\sum_{\lambda,P,Q}
       \sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}|\lambda,P,Q\rangle .
$$
The $N$ inputs encode the one-line values $g(1),\ldots,g(n)$.
The two output tableaux $P,Q$ each store the row and column of
every label in separate words. Values and coordinates start at one
and use ordinary binary words of width $w$. A separate shape field
is allowed.

**Theorem.** Consider any unitary circuit of binary gate depth $d$
with $G$ two-qubit gates, arbitrary single-qubit gates, unrestricted
connectivity and any number of clean ancillas. Require operator-norm
error $\delta$ on the legal input isometry, including all work wires
with ideal final value zero. For $0\le\delta\le1/4$,
$$
                         G\ge(5-o(1))N .
$$
This holds at any depth. The argument gives the same bound whenever
$\delta<\sqrt{2-2\sqrt{4/5}}$ and gives $G\ge(9/2-o(1))N$ for every
$\delta<\sqrt{2-\sqrt2}$. The leading constants use the physical
layout of the coordinate words. The order remains $n\log n$.

A wire can reach many outputs through a tree of gates that each
introduce one new ancilla. The key observation is that a single
qubit entering such a tree can only convey a few distinguishable
messages, even when the other inputs to the tree have been entangled
with the rest of the circuit.

## Inputs and outputs to count

Use the [dense light cones](young-cones.md#4-how-many-bits-are-forced).
For $m_0=\max(8,\lceil n/w\rceil)$, let $I_*$ consist of the bits at
positions $0$ through $\lfloor\log m_0\rfloor-2$ of every input word.
Every one of these $M=N-O(n\log w)$ inputs reaches every bit in
$P_*$ of the left tableau from that proof. In particular $2^d\ge M$.
A path follows directed qubit segments and may go from either input
of a two-qubit gate to either output.

Select a subset of $P_*$ comprising **both** coordinates of labels
$i>m_0$, at bit positions
$$
                 3\le u\le\lfloor\log m_0\rfloor-4 .
$$
Write $K'$ for its size. Omitting the initial $m_0$ labels and
$O(\log w)$ positions per coordinate leaves $K'=2N-o(N)$ bits.

We will also count all variable output bits. For $j\ge2$, entry $j$
can be in any row $r\in[1,j]$. For $r=1$ use a single row. For $r>1$
fill the first row of the hook $(j-r+1,1^{r-1})$ first and then the
rest of its column, putting $j$ at the bottom. Append further labels
to the first row. Transposing gives the same range for the column.
Either tableau can occur, for instance by using it on both sides.
Values $1,2$ separate the low bit and $1,2^a$ separate bit $a\ge1$
when $2^a\le j$. Thus at least
$$
 V=4\sum_{j=2}^n(1+\lfloor\log j\rfloor)=4N-O(n)
$$
output bits vary, using $\log(n!)=N-O(n)$.

For any legal Fourier label $x$, the legal input $F^\dagger|x\rangle$
produces the intended string with probability at least
$$
                        p=(1-\delta^2/2)^2
$$
by overlap with the ideal unit vector. In all cases here $p>1/2$.
Consequently every variable output bit has a path from some input
bit. Without one its distribution would be independent of the input
by pulling the observable backwards through the gates, whereas two
labels differing there require opposite outcomes with probability
above one half. This also counts bits rarely seen on basis inputs.

## How many strings can a few selected bits display?

Take at most five selected bits, with $x$ row bits and $y$ column
bits. At least $2^x+2^y-1$ different strings occur on legal labels.

Indeed any assignment to the row bits occurs with the indicated
column bits all zero. List the $q\le5$ distinct labels in the group,
including labels with only column bits. Give them distinct desired
rows by using the low three bits to store $2,\ldots,q+1$. Set the
designated higher row bits as requested and all others to zero.
Every resulting row is at least two and below $m_0/8$.

For this set $J$ of desired rows, prescribe initial row lengths
$\lambda_h=|\{r\in J:r>h\}|$, omitting trailing zeros. This is a
partition of size $\sum_{r\in J}(r-1)<m_0$. Each desired row is
addable because the row immediately above is longer by one.
Fill the partition by a standard tableau. For each subsequent
label in order, add it in its desired row if listed and at the end
of the first row otherwise. All listed labels exceed $m_0$. Adding
at other rows preserves the addability of a pending row. Each listed
label has column at most six, so all designated column bits vanish.
Transpose for the other family. The two families of strings intersect
only at the all-zero string. Pair the resulting tableau with itself
to get a legal Fourier label.

In particular two selected bits realize at least three patterns,
three bits at least five, and five bits at least eleven.

## Trees with one active input

Process gates in a topological order and keep all wires, including
idle wires and completed outputs. Call a wire **active** if it is
reachable from any of the $N$ inputs and **full** if it is reachable
from every input in $I_*$. Both output ancestor sets of a two-qubit
gate equal the union of its input ancestor sets. Assume $M\ge2$.

Let $L$ be the number of gates with two active inputs and full
outputs, and $z$ the number with zero active inputs. Start a
separate tree on each of the $2L$ output segments of the former
gates. Follow a tree through a gate with one active input, branching
into its two outputs. Stop at output terminals and at inputs of
gates with two active inputs. Absorb one-qubit gates into segments.
These trees are disjoint and cover all full wires. Indeed, going
backwards from a full wire through any gate with only one active
input gives a unique full predecessor. No initial wire was full.
Every selected bit is therefore a terminal in one of these trees.

**Capacity of a tree.** Suppose $q$ distinct patterns occur on its
selected terminals among legal labels. For each pattern choose one
legal label realizing it and take the inverse transform of that label
as the input. The receiver of the tree terminals can identify the
pattern with probability at least $p$ in each case. We claim
$$
                 qp\le4 .
$$
To see this, place the tree and the entire backwards circuits of
its inactive side inputs on a receiver side, excluding the root's
producer. All other gates and the data input terminals are on the
sender side. Inactive side inputs have only inactive ancestors, so
the sole directed segment from sender to receiver is the root qubit.
Arbitrary traffic in the other direction is allowed.

Run the circuit in topological order across this cut. Until the root
qubit $X$ arrives, the receiver memory $Y$ has a fixed reduced state
$\sigma_Y$ independent of the pattern. Sending systems away traces
them out on that side, and sender operations alone cannot change its
marginal. On arrival, every joint state obeys
$$
          \omega_{YX}\le2\sigma_Y\otimes I_X
                       =4(\sigma_Y\otimes I_X/2).
$$
Indeed, averaging with the conjugate by Pauli $Z$ on $X$ gives a
block diagonal matrix that dominates half the original. Each block
is bounded by $\sigma_Y$. Subsequent receiver operations and tracing
out outgoing systems preserve the inequality by applying the same
channel to the comparison state. Thus each final receiver state is
bounded by four times a single density matrix independent of the
pattern. Sum the correct-outcome probabilities for the $q$ disjoint
measurement events to get $qp\le4$.

If no inactive side input to this tree has previously passed through
a two-qubit gate, the stronger $qp\le2$ holds. The side inputs are
fixed independent pure states. The tree acts as a channel on its
root qubit alone, whose density matrix is at most $2(I_X/2)$.
This argument also covers a tree consisting of a single idle segment.

At most $2z$ trees can need the factor four. For each such tree
choose an inactive side input that has passed through a two-qubit
gate. Its last such gate had zero active inputs. The chosen wires
use distinct output segments of these gates, since a side input
becomes active upon entering its tree.

## Adding disjoint gate counts

When $p>4/5$, a tree with fixed pure side inputs has at most one
selected terminal, since three patterns would violate $qp\le2$.
Every other tree has at most two, since five patterns would violate
$qp\le4$. Hence
$$
                     K'\le 2L+2z .
$$
For the larger error range $p>1/2$, the corresponding maxima are
two and four terminals, using five and eleven patterns respectively.
Thus $K'\le4L+4z$ in that range.

Two additional counts are disjoint from $L$ and $z$.

* Only gates with exactly one active input increase the number of
  active wires, by one. At least $V-N$ such gates are required.
* Start with $M$ singleton components of the dense inputs. At each
  gate join the components represented among its dense ancestors.
  The dense ancestors on any wire always lie in one component if
  nonempty. Thus each merger connects just two components and needs
  two active inputs. A full output requires all $M$ inputs to be in
  one component. Of the $M-1$ mergers, at least the first $M-2$
  have no full output and hence are outside $L$.

For $K'>0$ and $M\ge2$ this gives
$$
 G\ge V-N+M-2+L+z
 \ \ge\ V-N+M-2+
 \begin{cases}
         K'/2 & p>4/5,\\
         K'/4 & 1/2<p\le4/5 .
 \end{cases}
$$
Using $V=4N-O(n)$, $M=N-o(N)$ and $K'=2N-o(N)$ gives the stated
bounds. No separately implemented Fourier stages or restrictions
on shared workspace enter the count.

The [finite checks](../../../tests/test_young_lower_bounds.py) build
the two families of local patterns, including repeated labels and
mixed row and column bits. The communication and gate counts above
are analytic.
