# AMR journal-version audit: verified statement, unresolved proof access

Audit date: 2026-12-02. Scope: Alagic–Moore–Russell (AMR), specifically whether the improved journal sieve gives a previously published competing bound after allowing its base group to grow. This is an AI-assisted source-verification report, not an exhaustive literature certificate.

## Outcome

The **journal's improved fixed-base bound is verified**, but an authorized full journal proof was **not obtained**. Consequently this audit does **not** certify that the improved algorithm fails, or succeeds, to yield the repository's bound under a growing-base specialization. That part of the novelty check remains open.

The strongest safe conclusion is: no matching prior upper bound has been established by the accessible AMR material; the journal theorem cannot simply be used with a group-independent hidden constant. Its complete dependence on a growing base group must still be checked in the journal proof or a demonstrably equivalent manuscript. The older preprint is not an adequate substitute for that check.

## Versions and statements

| Source | Verified fingerprint and locator | What was actually checked |
| --- | --- | --- |
| [Journal publisher record](https://doi.org/10.1145/1644015.1644034) | Gorjan Alagic, Cristopher Moore, Alexander Russell, *Quantum algorithms for Simon's problem over nonabelian groups*, ACM Transactions on Algorithms 6(1), Article 19, 19:1–19:15, 2009. Publisher publication date: 28 December 2009. | Publisher abstract and metadata; not the full proof. |
| [Journal preview](https://paperity.org/p/376719056/quantum-algorithms-for-simons-problem-over-nonabelian-groups) | Journal-layout text starts at 19:1 and is truncated near the beginning of 19:3. | Confirms the journal version and improved abstract; does not expose the algorithm's full analysis. The PDF link returns to ACM. |
| [Author-submitted preprint](https://arxiv.org/abs/quant-ph/0603251) | arXiv:quant-ph/0603251v2, 26 January 2007, 13 pages, title *Quantum Algorithms for Simon's Problem Over General Groups*. | Full preprint available; relevant §§3.1–3.4 and §4 inspected. Its rate is the older `2^{O(sqrt(r log r))}`, not the journal's improved rate. |
| [Russell's journal entry](https://russell-academic.github.io/publication/alagic-2009-zg/) | Dated December 2009; journal citation; retains the older “General Groups” title. | DOI link only, no manuscript attachment. Title alone must not identify a version. |

The journal abstract fixes a finite, constant-size group `G` and considers an oracle hiding either the identity subgroup or an involution `m=(m_1,...,m_r)` in `G^r`. Each coordinate is the identity or a conjugate of a known involution `mu`; an irreducible character satisfies `kappa(mu)=-kappa(1)`. It reports recovery in `2^{O(sqrt r)}` time. To expose rather than suppress the quantifiers, write this as `2^{O_G(sqrt r)}`. The full theorem number, proof-page range, constants, and finite-gate implementation costs were **not** verified. No checksum of a journal PDF can be supplied because its bytes were not obtained.

The conference version is **SODA 2007**, not STOC. The distinct Moore–Russell–Śniady sieve lower-bound paper appeared at STOC 2007.

## Verified preprint evidence and independent specialization

The following is **preprint evidence**, not a claimed reading of the improved journal proof. In v2, §3.1 (printed pp. 5–6) matches selected non-one-dimensional factors; §3.2 (p. 7) chooses progress constants using the fixed base group's representation theory. In §3.3 (pp. 8–9), the null-case isotypic law is

```text
P(tau | rho, sigma) = d_tau * multiplicity(tau in rho tensor sigma)
                     / (d_rho * d_sigma).
```

It acts on mixed coset states using known group operations. Thus supplied mixed states are not, by themselves, an obstruction to the decision sieve. The preprint's recovery reduction also uses modified hiding functions; its recovery interface must not automatically be identified with a samples-only recovery interface.

Here is a separate algebraic calculation showing why growing-base dependence is substantive. Let `G_b = S_b wr C_2`, `b >= 2`, and `D_b` be its largest irreducible dimension. For a matched dual, or a one-dimensional twist of a dual, each one-dimensional constituent has multiplicity at most one; at least one such constituent occurs. There are four one-dimensional characters of `G_b`. Therefore, for a matched factor of dimension `D_b`, the probability of obtaining any one-dimensional constituent is between

```text
1/D_b^2 and 4/D_b^2.
```

The number of irreducibles is `k_b=(p(b)^2+3p(b))/2`, where `p(b)` is the partition number. From `sum_rho d_rho^2=|G_b|=2(b!)^2` one has

```text
|G_b|/k_b <= D_b^2 <= |G_b|,
log(D_b^2) = 2 b log b + O(b),
P(one-dimensional child at maximum dimension)
    = exp(-2 b log b + O(b)).
```

This is a local transition calculation, **not a lower bound on every AMR-style algorithm**, and does not derive the journal's total running time. It does establish that treating the fixed-base one-dimensional-child probability as a uniform positive constant is invalid. The missing journal proof could change scheduling or exploit additional structure; this calculation does not rule that out.

The abstract's algebraic promise is compatible with this base group: the flip character is `-1` on `mu=(e,e,1)`, and `(s,s^{-1},1)` is conjugate to `mu`. Likewise, the common-flip embedding

```text
((a_i)_i, (b_i)_i, epsilon) -> ((a_i,b_i,epsilon))_i
```

places `(S_b^r) wr C_2` inside `(S_b wr C_2)^r`, with index `2^{r-1}`. A known transversal can be sampled and coherently relabeled to lift mixed subgroup coset states into the product group. Thus “wrong group family” or “mixed rather than pure input” alone would not justify excluding a growing-base application. Uniform costs and the complete dependence on `b` still need analysis.

## Authorized access log

All accesses below were read-only on 2026-12-02; no credentials, paywall bypass, author requests, or private uploads were used. HTTP 403 is recorded as an access failure, not proof that the article is paywalled; the publisher record labels it free access.

| Route / exact URL | Observed result |
| --- | --- |
| `https://dl.acm.org/doi/10.1145/1644015.1644034` | Publisher metadata/abstract available through web search. |
| `https://dl.acm.org/doi/pdf/10.1145/1644015.1644034` | Web retrieval unavailable; normal direct command-line retrieval returned HTTP 403, including the final retry. No PDF bytes received. |
| `https://dl.acm.org/doi/fullHtml/10.1145/1644015.1644034` | Full-text retrieval unavailable. |
| `https://dl.acm.org/doi/full/10.1145/1644015.1644034` and `https://dl.acm.org/doi/epdf/10.1145/1644015.1644034` | Web retrieval unavailable. |
| Normal browser access | In-app browser unavailable; browser inventory empty. No browser session or credential use. |
| `https://sites.santafe.edu/~moore/pubs.html` | Author's Simon-paper link leads to the old arXiv version. No journal manuscript located there. |
| `https://www.alagic.org/research/` | Author's public research page inspected; no matching journal manuscript located. |
| `https://www.alagic.org/wp-json/wp/v2/media?search=simon&per_page=100` | Public media search returned an empty list. |
| `https://www.cs.umd.edu/people/galagic` | Institutional profile leads to the author website. |
| `https://www.cse.uconn.edu/~acr/` | Old author URL returned HTTP 404. |
| `https://math.uconn.edu/person/alexander-russell/` | Institutional profile leads through the author's current website to GitHub Pages. |
| `https://russell-academic.github.io/publication/alagic-2009-zg/` | Journal entry has citation and DOI, no full-text link. |
| `https://russell-academic.github.io/publication/alagic-2007-fq/` | Conference entry has citation and ACM link, not a journal reprint. |
| `https://api.github.com/repos/russell-academic/russell-academic.github.io/git/trees/main?recursive=1` | Public author-site tree: 925 paths, not truncated. Only PDF path was `uploads/resume.pdf`; no journal PDF located. |
| `https://api.openalex.org/works/https://doi.org/10.1145/1644015.1644034` | Open-access location is arXiv quant-ph/0603251, explicitly labeled submittedVersion. No separate accepted/published manuscript location returned. |
| `https://api.crossref.org/works/10.1145/1644015.1644034` | Publisher-deposited full-text links are the same ACM landing-page and PDF endpoints. |
| `https://digitalcommons.lib.uconn.edu/dissertations/AAI3325609/` | Alagic's 2008 thesis is *Uncertainty principles for compact groups*. Abstract describes a different result; download route is ProQuest. No journal-equivalent reprint established. |
| `https://www.researchgate.net/publication/220390508_Quantum_algorithms_for_Simon%27s_problem_over_nonabelian_groups` | Journal record states no full text available. The separate “General Groups” full-text record is the older arXiv version. |
| `https://paperity.org/p/376719056/quantum-algorithms-for-simons-problem-over-nonabelian-groups` | Truncated journal preview only; no full analysis recovered. |

### Retained focused query strings

These are the 12 search strings retained from the final retrieval pass, not a count of every query in the broader prior-art audit. Direct URL and index requests above are separate from search queries.

```text
"Alagic" dissertation "Simon" quantum algorithms
"1644015.1644034" pdf
"Quantum algorithms for Simon" "sqrt" "2009" pdf
"Quantum algorithms for Simon" filetype:pdf -site:arxiv.org -site:researchgate.net
Gorjan Alagic "dissertation"
Gorjan Alagic "thesis" Connecticut 2008
"Simon's problem over nonabelian" -site:dl.acm.org -site:doi.org -site:researchgate.net -site:paperity.org -site:colab.ws
"Simon's problem over general groups" "19:1" pdf
"Uncertainty Principles for Compact Groups" "dissertation" Alagic
"1644034" "pdf" Alagic Moore Russell
"simon" "Alagic" site:sites.santafe.edu/~moore/ -site:arxiv.org
"simons" "Alagic" "talg" pdf
```

Results led to the publisher record, author CVs/sites, the UConn dissertation record, the truncated journal preview, and the old preprint. Some queries returned irrelevant results. They did not locate an accessible full journal proof.

## Consequence for novelty wording

Appropriate: “We have not identified an earlier matching bound in the sources checked. AMR's 2009 journal algorithm has a stronger fixed-base rate than its preprint. Its complete growing-base specialization has not been verified here because the journal proof was not accessible; our preprint calculation shows that the hidden base-group dependence cannot simply be ignored.”

Not supported by this audit: “AMR is inapplicable,” “the journal proof has been checked,” “AMR cannot be extended to the growing-base setting,” or an unqualified first/best-known certificate. Obtaining the full journal proof (or a version-matched author manuscript) is the remaining evidence needed to close this particular check.
