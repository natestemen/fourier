# Reading several positions of a fixed Boolean table

**Lemma.** Let $N\ge 2$, $1\le h\le N^{1/100}$, and fix any
$f:[N]\to\{0,1\}$, where $[N]=\{0,\ldots,N-1\}$. A nonuniform
Boolean circuit of size
$$
                       O(N/\log N)
$$
takes $h$ addresses and returns the $h$ requested values of $f$ in
order. The constant is absolute. The addresses may repeat. We use
ordinary binary words and gates of fan-in at most two, with free
fan-out. All logarithms are base two.

The circuit depends on the table. There is no cost claim here for
constructing the circuit or for a table supplied as input. The proof
is by existence, and the resulting circuit is deterministic and exact
for every simultaneous choice of addresses. If desired, one can
compute into clean work bits, copy the outputs, and reverse the
computation with constant overhead in bounded-arity reversible gates.

We give each key sixteen candidate bins. For any set of at most $h$
keys the circuit can choose distinct bins without looking at the
table values. Within a bin the circuit needs to store the values
only for keys that can reach the bin. Two small dense tables suffice
to do this without storing a long address next to every bit.

## 1. Two elementary circuit constructions

**One dense table.** A Boolean function on $v$ bits with $M=2^v$
entries needs at most $O(M/v)$ gates for $v\ge 1$. For $v\ge4$ split
the address into a prefix of $v-b$ bits and a suffix of
$b=\lfloor\log v\rfloor-1$ bits, so $v/4<2^b\le v/2$.
All equality indicators for a word of $a$ bits cost $O(2^a)$ gates
together. Form the indicators for successive prefixes by adjoining a
literal to each shorter one. Do this for both parts of the address.

From the suffix indicators make **all** Boolean functions of the
suffix. For each nonempty subset of suffixes, OR one indicator with
the previously formed OR for the remaining subset, starting at zero.
The cost is at most $2^{2^b}\le 2^{v/2}$. For each prefix, AND its
indicator with the appropriate function of the suffix, chosen by
fixed wiring, and OR the answers. This costs $O(2^{v-b})=O(M/v)$.
The finitely many smaller widths use a larger absolute constant.

**Hash functions.** Write $u=\lceil\log N\rceil$. For $r\le u$ we
can choose a random function $[N]\to[2^r]$ with independent uniform
outputs on every set of at most $k$ distinct keys. Each fixed choice
costs $O(k u^3)$ gates per evaluation. Identify the $u$-bit keys
with elements of $\mathbb F_{2^u}$, evaluate a polynomial of degree
at most $k-1$ with independent uniform field coefficients, and keep
$r$ coordinates. The Vandermonde matrix on any $s\le k$ distinct
points has rank $s$, giving the claimed independence. Field addition
is bitwise XOR. In a fixed binary basis each product coordinate is a
fixed bilinear form, costing $O(u^2)$ gates. Horner evaluation gives
the bound.

## 2. A simultaneous choice of bins

For sufficiently large $N$ set
$$
 D=16,\qquad R=2^{\lfloor(3/4)\log N\rfloor},\qquad
 B=2^{\lceil(1/4)\log N\rceil+6}.
$$
Choose independently $D$ functions $g_d:[N]\to[R]$ as in §1 with
$k=\max(h,8)$. Count a repeated choice by the same key as another
incidence. There is a choice with both properties below.

1. For every set of $s$ keys, $1\le s\le h$, the $Ds$ incidences
   reach more than $Ds/2$ bins.
2. Every bin has at most $B$ incidences in total.

For the first condition put $q=Ds/2=8s$. For a fixed set of $s$
keys their choices are independent, and $q<R$ for large $N$.
The failure probability at size $s$ is at most
$$
 \binom Ns\binom Rq (q/R)^{Ds}
 \le \left[\frac{eN}{s}\left(\frac{8es}{R}\right)^8\right]^s
 \le \left[C N^{-5}s^7\right]^s .
$$
Here $e$ is the base of natural logarithms, $C$ is an absolute
constant, and $R\ge N^{3/4}/2$. The sum over $s\le h$ tends to zero
since $N^{-5}h^7\le N^{-4.93}$.

For a fixed bin let $X$ count its incidences. It is a sum of $DN$
eight-wise independent indicators of mean $1/R$. Its expectation
$\mu=DN/R$ lies between $16N^{1/4}$ and $32N^{1/4}$, so $B\ge2\mu$.
Expand $\mathbb E(X-\mu)^8$ in centered indicators. A term with an
index appearing just once vanishes. A surviving term has at most
four distinct indices, and each centered indicator has every absolute
moment of order at least two bounded by its variance, at most $1/R$.
Consequently
$$
 \mathbb E(X-\mu)^8
 \le C'\sum_{a=1}^4(DN)^a R^{-a}
 = O(\mu^4).
$$
Thus $\Pr[X>B]=O(\mu^{-4})=O(N^{-1})$. The union bound over $R$
bins gives $O(N^{-1/4})$. Fix functions satisfying both conditions.

## 3. A table for a bin

Fix one bin and let $S$ be its set of candidate keys. By §2,
$|S|\le B$. There are two functions $a,b:[N]\to[4B]$ of circuit
size $O(u^4)$ each and two hardwired Boolean tables $A,C$ on $[4B]$
such that
$$
                 f(x)=A(a(x))\oplus C(b(x))\qquad(x\in S).
$$

For the proof choose $a,b$ independently as in §1 with $k=u$.
For large $N$ we have $\log(4B)\le u$. Make a bipartite multigraph
on two disjoint copies of $[4B]$, with an edge $(a(x),b(x))$ for
each $x\in S$. We show that this graph is a forest with positive
probability.

For any even $2\le l\le k$ a cycle has an ordered list of $l$
distinct keys and one of two choices of starting side. Its endpoint
equalities have probability $(4B)^{-l}$ for a given list and side.
Indeed the successive equalities alternate between sides, pairing
disjoint endpoint variables on each side. This includes parallel
edges as cycles of length two. The probability of any such cycle is
at most
$$
               \sum_{l\ge2,\ l\ {\rm even}}2\cdot4^{-l}
                           \le 1/6 .
$$
A longer cycle contains a simple path of $k$ edges. The same count
with just $k-1$ endpoint equalities bounds the probability of such
a path by
$$
            2B^k(4B)^{-(k-1)}
                 =2B\,4^{-(k-1)}=o(1).
$$
Only $k$ distinct keys were used in this last test.

Fix a forest. In each tree set one vertex bit to zero, then propagate
bits along edges so that their endpoint XORs are the edge labels
$f(x)$. There are no inconsistent choices. The two vertex parts
give the tables $A,C$. This construction takes place when choosing
the circuit. The tables require no runtime consistency checks.
By §1 the gate count for one query to this bin is
$$
                     O(u^4+B/\log B).
$$
For keys outside $S$ any answer is allowed.

## 4. Routing and total size

On the $h$ input words compare every pair for equality and retain the
first occurrence of each key, using active flags. Compute all $D$
candidate bins for every word. The first condition in §2 implies that
among the active keys some candidate bin occurs exactly once, since
otherwise at most half as many bins as incidences could occur.
Assign its key to it and deactivate that key. The same argument holds
for every remaining nonempty subset. A chosen bin cannot occur again
because it had a unique active incidence when selected.

Unroll $h$ steps, allowing idle steps when no keys remain. In each
step compare all active incidences for equality and take the first
unique incidence in a fixed order. Prefix ORs give these selection
flags. Store the selected bin for its input word by multiplexing.
This stage, including the hashes and the initial equality tests,
uses $O(h^3u+h\max(h,8)u^3)$ gates since $D$ is fixed.

For each bin, test all retained words for assignment there and OR
their masked address bits to present the unique assigned word, or
zero at an unused bin. Use the circuit of §3 once per bin. Select
the corresponding output for each retained word by the same assignment
flags. Copy the resulting values to repeated queries using the
original equality tests. This wiring with its tests and masks costs
$O(hRu+h^2u)$ gates.

Altogether the count is
$$
 O\!\left(h^3u+h\max(h,8)u^3+hRu+Ru^4+
                         \frac{RB}{\log B}\right)
                  = O(N/\log N).
$$
Indeed $RB\le 128N$, $\log B\ge(\log N)/4$, and all other terms
are bounded by $O(N^{0.76}u^4)$. A direct lookup for the finitely
many smaller sizes completes the bound.
