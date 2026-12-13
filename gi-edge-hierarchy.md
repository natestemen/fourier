# A scalable joint predictor that beats every smaller-copy measurement

**What is being compared?** Both procedures get copies for the same
unknown permutation \(s\) and must output two vertices, one from each
side. Let \(\delta_\ell^\star\) be the largest possible excess over
\(1/m\) for a measurement on \(\ell\) supplied copies, averaged over
a uniform secret. The measurement may choose **both** endpoints and may
use unlimited computation. Compare it with the explicit polynomial-gate
[overlapping-mask predictor](gi-edge-coupling.md), which uses more copies
but still only \(O(\log m)\). There is a polynomial separation in **excess
accuracy**, not in total success probability.

For example, give the benchmark \(\lfloor\log_2 m\rfloor\) copies and
the explicit circuit \(\lceil\log_2(m^5+1)\rceil\) copies. As \(m\)
increases, the circuit has at least \((1-o(1))m^2\) times the advantage
of the best possible benchmark measurement. Both probabilities remain
very close to guessing. A same-total-copies comparison is also possible
when smaller measurements retain only their independently relabeled pair
outputs, as specified below.

## An upper bound for every smaller-copy measurement

Let \(\delta_{\rm F}=b/(2m)\) be the one-filter bias, where
\(b=\sum_{\lambda\vdash m-1}d_\lambda^3/((m-1)!)^2\). For every
\(\ell\ge1\), regardless of the available gates,
\[
                   \delta_\ell^\star \le m^2(2^\ell-1)\delta_{\rm F}.
\]
To prove it, for a fixed potential edge \(e=(i,j)\) let \(C_e\) be the
average of \(R_{h_s}\) over all permutations having that edge. After
known independent relabelings this is exactly the hidden-swap class
average in the embedded child group \(S_{m-1}\wr C_2\). The larger
regular representation restricts to a direct sum of copies of the child
regular representation. Hence the normalized trace of \(|C_e|\) is \(b\).
Its ordinary trace is zero because every translation in it changes the
flip bit; its positive part has normalized trace \(b/2\).

Write \((C_e)_J\) for the simultaneous lift on a nonempty set of
coordinates \(J\). The same positive-part trace holds for every lift:
in anchor and relative coordinates it acts on one regular register and
as identity on the rest. Expanding the \(\ell\)-copy hidden states,
the edge likelihood is \(m^{-1}(I+\sum_{J\ne\varnothing}(C_e)_J)\).
For any valid pair-output measurement \(E_e\), completeness cancels the
identity term against random guessing. With \(\tau\) the normalized trace,
\[
  \delta=\frac1m\sum_e\sum_{J\ne\varnothing}\tau(E_e(C_e)_J)
         \le\frac1m\,m^2(2^\ell-1)b/2 .
\]
The inequality uses only \(0\le E_e\le I\): drop the negative part and
bound the positive part by its trace. In particular, no commutation or
one-copy restriction on the effects was assumed.

## Combine with an achieved lower bound

The explicit circuit tests \(R\) distinct masks of the **same**
\(\lceil\log_2(R+1)\rceil\) copies before reporting one pair. Its proven
lower bound is \(R\delta_{\rm F}[1-2(R-1)w]\), where
\(w=\sum_{\lambda\vdash m-1} d_\lambda^4/((m-1)!)^2\) vanishes faster
than any inverse polynomial. Therefore for any polynomial \(R\),
\[
  \frac{\delta_{\rm circuit}}{\delta_\ell^\star}
       \ \ge\ \frac{(1-o(1))R}{m^2(2^\ell-1)}.
\]
The common small factor \(\delta_{\rm F}>0\) cancels in the comparison,
**not** in the actual success probability. With \(R=m^5\) the example
follows. More generally for fixed \(a\ge0,\ k>0\), using
\(R=\lceil m^{a+k+2}\rceil\) exceeds the best
\(\ell=\max(1,\lfloor a\log_2 m\rfloor)\)-copy bias by an asymptotic
factor at least \((1-o(1))m^k\), including against the one-copy optimum
at \(a=0\). Each trial has polynomial gate and workspace costs, including
precision sufficient to resolve the tiny bias in the ideal gate model.
Nor do polynomially many independent, relabeled *classical pair outputs*
of this circuit suffice: for each secret the two cell probabilities give
total variation distance exactly \(|\delta_{\rm circuit}|\) from a uniform
edge, and product distance is at most the sum of the single-run distances.
The [finite checks](tests/test_gi_edge_hierarchy.py)
test the likelihood expansion and the positive-part trace used above.

## Same copy budget if only smaller pair predictions are retained

Consider a protocol with the *same* total of \(T\) supplied copies. It
can choose successive block sizes \(1\le b\le\ell\) and within-block
measurements adaptively. Its interface is restrictive: each block
returns just one independently [randomly relabeled pair](gi-point-detector.md),
with the relabeling undone on the pair, but no relabeling seeds, internal
outcomes or quantum workspace retained. Classical computation on the
entire history of returned pairs is unrestricted.

For a fixed secret and any fixed past, the twirled block output is
uniform within the correct cells and within the wrong cells, so its
total variation distance from uniform is exactly its absolute edge bias.
The upper bound just proved applies to either sign since the positive and
negative parts of each lifted filter have the same trace. Thus one can
couple the next block result to a uniform pair except with probability
\(m^2(2^b-1)\delta_{\rm F}\), as long as the two pasts agree. For
adaptive block sizes, charge this at most
\(b\,m^2(2^\ell-1)\delta_{\rm F}/\ell\) since \((2^b-1)/b\) increases.
Summing up to the total copy budget bounds the transcript distance by
\( (T/\ell)m^2(2^\ell-1)\delta_{\rm F}\). The reference transcript is
independent of \(s\); its final pair guesses correctly with probability
\(1/m\) under a uniform secret, whatever classical processing is used.

Take \(T=\lceil\log_2(m^5+1)\rceil\) and
\(\ell=\lfloor\log_2 m\rfloor\). The joint circuit therefore has at
least \((1-o(1))m^2/5\) times the best positive excess of protocols with
this smaller-pair interface **on the same number of input copies**.
The restriction matters: arbitrary classical outcomes from a block can
carry information beyond correct-versus-wrong pair probabilities, and
conditioning on retained twirling seeds can also break the argument.
This is not a separation from unrestricted adaptive or separable POVMs.
