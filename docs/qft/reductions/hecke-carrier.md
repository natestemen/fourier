# A full Young QFT from transport to the signed RSK endpoint

In the [real Hecke convention](hecke-barrier.md#1-basis-trace-and-conventions)
let $W_n(t)=F_n(0)^T F_n(t)$. Suppose there are clean circuits
for $W_N(-T)$ on permutation words, for $N=n,2n$ and
$T=O(\log(n/\epsilon))$ as chosen below. Then a full two-index
Young QFT to operator error $\epsilon$ costs
$$
 O(\log(2n))\text{ transport calls at precision }
 \Theta(\epsilon/\log(2n))\quad+\quad\widetilde O(n)
$$
bounded-arity gates outside the calls. The same reduction implements
**both directions of RSK** with the same overhead. There is no promise
on the permutation, either tableau or the shape. The hypothesis is
open. In particular, the [known short interval](hecke-uniform.md)
does not meet it.

With more repetitions the [precision variant](hecke-accuracy.md)
allows constant error and arbitrary input-dependent phases for
the block motions on the padded words. Only the final size-$n$
step needs accuracy scaling with $\epsilon$.

The idea is to move a hidden Young carrier into the first labels of
a larger tableau. A rectangle reveals only its first few columns,
which suffices because one can also replace those columns coherently.
Successive strips double in width and halve the height bound. The
remaining multiplicities never have to be identified.

## 1. The available action

Write $w(P,Q)$ for the permutation with insertion tableau $P$ and
recording tableau $Q$. The [endpoint estimate](hecke-crystal.md)
gives a signed permutation $C_N$ and an ideal transport
$$
 C_N|w(P,Q)\rangle=(-1)^{\sum_i(i-1)\lambda_i}|P,Q\rangle,
 \qquad W_N^*=F_N(0)^TC_N .
$$
Here the superscript star denotes the endpoint. Left multiplication
$L_h$ of permutation words is cheap by sorting. Thus
$$
 A_h=(W_N^*)^\dagger L_h W_N^*
    = C_N^T\left[\bigoplus_\nu(\rho_\nu(h)\otimes I)\right]C_N          \tag{1}
$$
acts on the insertion tableau in ordinary Young coordinates, keeping
the recording tableau fixed. Both signs cancel inside each shape.
Only one particular block exchange $h$ is used in each round.

## 2. Reading a rectangle when its recording tableau is fixed

Let $B=(b^H)$, a rectangle of width $b$ and height $H$, and $a=bH$.
If a word of distinct labels gives a pair $(U,V)$ of this shape,
then the letter at time $V(i,j)$ is
$$
                         U(H+1-i,j).                            \tag{2}
$$
To see this, delete cells in decreasing order of $V$ by inverse
row insertion. In each column $j$, let $d_j$ count previous deletions.
Inductively the column has shifted up by $d_j$ cells. On deleting
from $j$, one has $d_{j+1}\ge d_j+1$ if $j<b$, since the bottom
cell being deleted is removable. As an entry from row $r$ moves up,
the entry directly above in column $j$ is smaller. Any entry in
column $j+1$ of the upper row comes from original row
$r-1+d_{j+1}\ge r+d_j$ and is larger. Thus the rightmost smaller
entry is directly above. Each deletion shifts just this column up,
ejecting its former top entry. This proves (2).

Use the column-major standard tableau $D_\alpha$ of any shape
$\alpha$, numbered down columns from left to right. In fact
$w(U,D_\alpha)$ always reads the columns of $U$ from left to right,
bottom to top. To insert column $j$, earlier columns are full.
At each bump the preceding column entry in that row is smaller,
so the new letter enters column $j$. Inducting along its descending
run proves the assertion. Conversely each column boundary is an
ascent, since the top of the preceding column is smaller than
the bottom of the next. Splitting into maximal descending runs
recovers $U$ with no shape promise. Both conversions use only
sorting, segmented counts and their reverses.

## 3. Exposing the first columns of an arbitrary insertion tableau

First take $w(P,Q)$ of size $m$ with shape $\lambda$ of height at
most $H$. **There is no width restriction.** Choose any fixed
tableau $I$ of $B$ and prepend the direct sum factor
$$
             w(I,D_B)\oplus w(P,Q).
$$
All letters of the second word are shifted by $a$. They insert
strictly to the right of the first $b$ columns, reproducing $P$
shifted by $b$ columns and $a$ labels. The recording tableau
is likewise $D_B$ followed by the shifted $Q$. Denote these
horizontal concatenations by $I\mid P$ and $D_B\mid Q$, of
shape $\nu=B+\lambda$.

Let $h$ send $a+i$ to $i$ for $1\le i\le m$ and $j$ to $m+j$
for $1\le j\le a$. Apply (1) at size $a+m$. In tableau coordinates
the result has the form
$$
       \sum_S c_S\,|PS,D_B\mid Q\rangle,\qquad
       S\in{\rm SYT}(\nu/\lambda),\qquad\sum_S |c_S|^2=1,        \tag{3}
$$
where $PS$ means the first $m$ labels are $P$, followed by $S$.
The $c_S$ depend on $\lambda,B,I$ but are **independent of $P$**.
Indeed the last $m$ labels of $I\mid P$ carry exactly the straight
Young representation of $\lambda$ since their contents are
translated by the same amount. Conjugation by $h$ transports
this action to the first $m$ labels. Restriction to that subgroup
is a direct sum of straight Young modules, with one copy per
legal remaining path. Schur's lemma on each copy gives (3),
including the same scalar for every carrier vector. This does
not assume a multiplicity-free restriction.

Every word in (3) has its first $a$ positions recording $D_B$.
All later steps append boxes strictly to the right of column $b$.
A row insertion path moves weakly to the left as it descends,
since the cell below a bumped entry, if present, is larger.
Consequently no later step can have touched the first $b$
columns. The first $a$ positions therefore display those columns
of $PS$ exactly by (2). The entries at most $m$ in that display
are precisely the first $b$ columns of $P$, on every branch $S$.

## 4. Replacing the exposed columns without disturbing the tail

Let $k$ be the number of displayed entries at most $m$. Save these
columns, including their labels. Replace their entries by
$1,\ldots,k$ in column-major order. On the remaining labels of $P$
use the increasing bijection onto $k+1,\ldots,m$. Denote the result
by $P'$. It is standard since the replacement is an initial
collection of columns and all entries to its right are larger.

This acts on (3) by the literal change $PS\mapsto P'S$.
To implement it, relabel the letters of the first $a$ positions
using the display. Relabel those of the suffix at most $m$ by the
increasing bijection, leaving all labels greater than $m$ alone.
Indeed the suffix inserts as a separate tableau of the columns
to the right of $B$, by the path argument in §3. Relabeling it
in increasing order preserves those insertions. The resulting
horizontal concatenation is standard. To check that the suffix
still avoids $B$, at each step in the separate insertion every
new entry in row $i$ is at least the **final** leftmost entry
of that row of the right tableau. This follows because an occupied
cell can only decrease under later bumps. Thus the new entry is
larger than the fixed right boundary of row $i$ of $B$, as required.
The recording path is unchanged.

All relabelings and inverses use sorting on linear-size arrays.
The saved columns recover the old labels, so these operations
are reversible on the image. Any temporary description of the
relabeling can be cleared using those columns and the new word.
Branch invariance in (3) now matters. Applying $A_h^\dagger$
gives exactly
$$
           w(I,D_B)\oplus w(P',Q)
$$
tensored with the saved columns, since the opaque suffix vector
has not changed. The first factor is fixed and is erased.
No phase estimation, projection or copy of the old word is left.

## 5. Iterating on the remaining subword

We use two standard consequences of
[Knuth equivalence and RSK symmetry](https://math.berkeley.edu/~corteel/MATH249/08.0_pp_286_560_Symmetric_Functions.pdf#page=130).
Suppose the smallest $s$ labels fill an initial set of whole
columns. Gather the subword of letters greater than $s$, subtracting
$s$ to standardize.

* Its insertion tableau is the remaining columns shifted left.
  In fact restriction to an interval of values preserves Knuth
  equivalence. A local relation either remains a relation or
  becomes an equality, since retaining the two exchanged extreme
  letters retains the middle one. Use the column-reading
  representative from §2 and delete its initial columns.
* Changing just this subword while preserving its recording
  tableau preserves the full recording tableau. In the inverse
  permutation this replaces the final interval of positions
  by a Knuth-equivalent sequence. The two sequences are the
  inverse standardized subwords with their labels mapped
  increasingly to the common set of original positions.
  Knuth equivalence is preserved by prefixing the same sequence.
  The smallest $s$ letters retain their insertion tableau by
  interval restriction. Since the full shape stays fixed, they
  still occupy exactly the same whole columns. The first point
  identifies the remaining columns after the change.

Start with $s=0$. At round $j=0,\ldots,\lfloor\log_2 n\rfloor$
use
$$
                 b=2^j,\qquad H=\lfloor n/b\rfloor .
$$
The previous rounds have dealt with the first $b-1$ columns.
Any row still present had at least $b$ cells originally, so
$H$ is a valid height cap. Apply §§3–4 to the gathered subword
and scatter it back, leaving smaller letters in place. Increase
$s$ by the number of newly saved cells. The two facts above
show inductively that the full word retains its recording
tableau, the processed columns are now column-major, and the
other entries are ranked increasingly among their original
labels. To record the original labels at each round, retain
the sorted list of labels still available. Update by deleting
the newly emitted entries. This update has an inverse by sorted
merge, and the list is empty at the end.

**Public sizes.** The gathered length $m=n-s$ can be coherent.
Pad the gathered word to $n$ by appending $m+1,\ldots,n$, which
adds cells at the end of the first row only. Apply (3) with
this padded size and replace only the displayed entries at most
$m$, relabeling the rest of that interval increasingly. The proof
of §4 applies unchanged, even for $m=0$. The padded recording
path is unchanged, and inversion of the padding removes precisely
the fixed final letters. To obtain a single public size $2n$
for (1), one may also append $n-a$ increasing high letters
**after the entire direct sum** and extend $h$ by the identity.
The action on the first $a+n$ labels is identical by Young
restriction. The higher path and recording labels are fixed
throughout, so those dummy letters can be removed before the
display and reinserted before undoing (1).

Alternatively, take the public padding length to be the next
power of two $n_0\ge n$. Run the rounds with $H=n_0/b$ and
pad the gathered word to $n_0$ as above. Now all rectangles have
area $n_0$ and **exactly the same exchange of equal halves** on
$2n_0$ letters suffices for the entire RSK conversion. Only
the display dimensions change between rounds.

After all rounds the saved columns constitute $P$ and the word
is $w(D_\lambda,Q)$. Invert the permutation by sorting.
By RSK symmetry the result is $w(Q,D_\lambda)$, decodable by
§2. The last counters and shape data are functions of the
saved columns. Routing to gather and scatter uses the same
positions within each round, recognizable by the unchanged
threshold $s$ before updating it. Old thresholds are also
recoverable by counting the saved cells in earlier columns.
This gives a reversible conversion
$$
                         |w(P,Q)\rangle\longleftrightarrow |P,Q\rangle .
$$
One additional phase computed from the row counts gives $C_n$.

## 6. Cost and accuracy

Let $r=\lfloor\log_2 n\rfloor+1$. The conversion uses $4r$
transport calls or adjoints at size $2n$. All other operations
cost $\widetilde O(n)$ including reversible sorting and cleanup.
Use
$$
                 F_n(0)=C_n(W_n^*)^\dagger
$$
for one more call at size $n$. For $L=4r+1$ and $0<\epsilon<1$,
take each implemented transport within $\epsilon/(2L)$ of its
finite endpoint and choose
$$
              T=\log\!\left(16 L\binom{2n+1}{2}/\epsilon\right).
$$
The [operator estimate](hecke-crystal.md) bounds the remaining
per-call error by $\epsilon/(2L)$. Unitary telescoping on ideal
inputs proves the clean error, including the reverse conversion
and arbitrary references. Using fresh work per call increases
the maximum per-call workspace by at most $L$, in addition to
$\widetilde O(n)$ temporary routing space.

The [finite checks](../../../tests/test_hecke_carrier.py) exercise the
rectangular display, the transported multiplicity vector, direct
word relabeling on every occupied branch, and the repeated subword
replacement. The reduction does not provide the required large
relative transport circuit.
