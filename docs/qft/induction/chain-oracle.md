# A local weight table for each remaining chain

This lemma supplies the heavy-chain evaluations in
[batched skew preparation](skew-batching.md). It specializes the
[dyadic log-potential calculation](time-cuts.md) to queries known
to stay inside one chain. The key is to **route the relevant source
moments to each chain before the sequential draws**.

## Statement

In directional contents $z=\sigma c$, let $D$ consist of $k$ sites
in at most $m$ nonempty integer chains $[l_i,u_i]$. There is at least
one missing integer between chains. Translate the endpoints, including
every $u_i+1$, to $[0,N)$ for $N=2^d$. The lists and sampled positions
can be coherent. For $q\in[l_i,u_i]$ define
$$
 a_q=\frac{\prod_j |u_j+1-q|}{\prod_{j:l_j\ne q}|l_j-q|},
 \qquad w_{l_i}=a_{l_i}.
$$
This is the weight with a possible zero predecessor factor omitted.
For $b\ge1$, one reversible preprocessing circuit of size
$m\,\mathrm{poly}(d,b,\log(2m))$ makes a local summary of
$\mathrm{poly}(d,b,\log(2m))$ bits for each chain. Given the
summary **in a fixed physical slot** and a query in that chain, a
circuit of the latter size XORs an approximation of $a_q$ with
relative error at most $2^{-b}$ into an answer word and clears its
scratch. Both bounds count inverse tapes.

An arbitrary coherent chain index does not give a cheap indexed read.
Copy or move the summaries into the heavy-chain slots once by a sorting
network. Each such slot then evaluates its current start directly.
For the final checks on many chosen labels, perform one batched interval
join to deliver the summaries, evaluate locally and undo the join.
The summaries refer to the initial $D$ of the batch. Prefix changes
use the separate multiplicative corrections of the skew calculation.

## Only eight target boxes per scale

Charge $u_j+1$ by $+1$ and $l_j$ by $-1$. Sum the signed logarithms
of distances. Self terms contribute zero by the omission rule. The
unit-distance terms also contribute zero. Every other target-source
pair has a unique coarsest dyadic scale $w=2^\ell$ on which their
box indices differ by at least two. The signed offset is then
$\pm2$ or $\pm3$ and the parents are neighbors.

At each scale let $L=\lfloor l_i/w\rfloor$ and
$U=\lfloor u_i/w\rfloor$. No charged site lies strictly between
$l_i$ and $u_i+1$. Consequently each charged source has box index
at most $L$ or at least $U$. An interaction with a target in this
chain can only use a target box in
$$
 [L,U]\cap\big( [L,L+3]\cup[U-3,U]\big).
$$
Keep these eight public slots, suppressing duplicates by a local
comparison. For each one request all four offsets with the parent
test. Mask out-of-range addresses and absent records. This argument
includes the chain's own endpoints even for very long chains.

For a source box of index $f$, put $C=2fw+w-1$, twice its center.
Store the signed integer moments
$$
 M_r=\sum_{s\text{ in box}} e_s(2s-C)^r,\qquad 0\le r\le p,
$$
where $e_s$ is the charge. These have at most
$O(1+\log(2m)+pd)$ bits. At each scale group the $2m$ padded
sources by box index using a sorting network and segmented sum.
Broadcast these moments to the $O(m)$ padded requests using the
[batched XOR lookup](../../../experiments/audit_lookup.py). Repeated queries
are allowed. Copy the chain summaries to their fixed slots and
reverse the computation. There are $d$ scales. No loop over the
integer lengths of the chains is needed.

## Local evaluation and error

Use $p=b+8+\lceil\log_2(2m+1)\rceil$. Scan the summary locally,
retaining only records for the actual target box at each scale.
The contribution from each accepted source box is approximated by
$$
 M_0\log(|2q-C|/2) - \sum_{r=1}^{p}
       \frac{M_r}{r(2q-C)^r}.
$$
The signed ratio $(2s-C)/(2q-C)$ has absolute value at most $1/3$.
The log-series tail per endpoint is bounded by
$3^{-p}/(2(p+1))\le2^{-p}$. Evaluate the leading logarithm to
absolute error $2^{-p}$. One way is to write its argument as
$2^h z$ with $1\le z<2$ and use the series for
$2\operatorname{atanh}((z-1)/(z+1))$, also at $z=2$ for $\log2$.
The argument has magnitude at most $1/3$. Taking
$p+\lceil\log_2(d+1)\rceil+2$ terms suffices including the
multiplier $h\le d$.

All truncated expressions can be evaluated as exact rational numbers
before rounding. There are only $O(d)$ local records and polynomially
many terms of polynomial bit length, so even multiplying their
denominators gives polynomial bit length. The sum of $|M_0|$ over
accepted records is at most $2m$ because each endpoint contributes
at only one scale, if at all. The total error in the log is at most
$4m\,2^{-p}<2^{-b-7}$. In particular an endpoint group with zero net
charge can still have nonzero higher moments and must be retained.

For completeness, $1/k\le a_q\le k$. The individual factors
$(s-q+1)/(s-q)$ for $s\in D\setminus\{q,q-1\}$ telescope to the
endpoint formula. The largest product of the factors above one uses
the closest positive distances $1,\ldots,k-1$, and the smallest
product of those below one uses negative distances $-2,\ldots,-k$.
Hence the approximate log has magnitude below $d+1$. Divide by
$R=2^{\lceil\log_2(d+1)\rceil}$, Taylor expand the exponential to
degree $v=b+10+\log_2 R$, and take the exact rational $R$th power.
On $[-1,1]$ the relative Taylor error is at most
$e^2/(v+1)!\le8\,2^{-v}$. Raising to power $R$ therefore adds
relative error at most $\exp(8R2^{-v})-1$. With the log error and
rounding down to $b+d+4$ fractional bits the total relative error
is below $2^{-b}$. Here $R<2(d+1)$, so the exact intermediate
numerators and denominators still have polynomial bit length.

Use ordinary reversible integer arithmetic, inactive masks and
nonzero denominator defaults on invalid inputs. In the query
circuit copy the result and reverse every calculation. In the
outer batch keep the original chain records until all queries
and inverse operations are finished. The bound applies uniformly
to coherent inputs by direct sum over the unchanged controls.

[Small exact tests](../../../tests/test_chain_oracle.py) check pair coverage,
signed moments, duplicate suppression, relative accuracy after
exponentiation and the size of the summary for a long chain.
