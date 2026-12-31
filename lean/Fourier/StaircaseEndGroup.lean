import Fourier.StaircaseEndArithmetic
import Fourier.StaircaseProfileLocalRows

/-!
# Contract for segmented sorting and reduction

Each segment describes a list of triples (live, key, value) computed
by bounded word expressions. Discard the zero-flagged records, remove
duplicate pairs and sort by key. The free columns of the result are
the total number of distinct pairs, the distinct keys in ascending
order, and the minimum and successor of the maximum value per key.
A missing key defaults to a public arithmetic progression. Reductions
at that default key are permitted, equivalent to a second sorted join.

The output is a fixed gather of bits of bounded expressions over those
columns. Constants and untouched input wires are free except for a
shared pair of Boolean constants. The segment lengths bound the size
of the sorting networks. No permutation or endpoint label is an input
to this compiler.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group
open CliffordT Unsigned

variable {n h d m : ℕ}

structure Segment (n d h : ℕ) where
  live : Fin h → Scalar n
  key : Fin h → Scalar n
  value : Fin h → Scalar n
  base : ℕ
  room : base+h ≤ 2^d
  flags : ∀ i, Build d ∅ (live i) 4
  keys : ∀ i, Build d ∅ (key i) 4
  values : ∀ i, Build d ∅ (value i) 4
  range : ∀ i x, value i x + 1 < 2^d

namespace Segment
variable (L : Segment n d h)

def data (x : Bits n) :=
  (Finset.univ.filter (fun i => 0 < L.live i x)).image (fun i => (L.key i x,L.value i x))

def count (x : Bits n) := (L.data x).card
def row (i : Fin h) (x : Bits n) := LocalRows.index (L.data x) L.base i.val
def first (i : Fin h) (x : Bits n) := LocalRows.first (L.data x) (L.row i x)
def last (i : Fin h) (x : Bits n) := LocalRows.last (L.data x) (L.row i x)

def free : Scope n :=
  {f | f = L.count ∨ ∃ i : Fin h, f = L.row i ∨ f = L.first i ∨ f = L.last i}

end Segment

variable {I : Type} {len : I → ℕ} (L : ∀ i, Segment n d (len i))

def pool : Scope n := {f | ∃ i, f ∈ (L i).free}

def digit (s : Scope n) (d : ℕ) (z : Bits n → Bool) :=
  ∃ (f : Scalar n) (e : ℕ) (i : Fin e), e ≤ d ∧ Build d s f 16 ∧ ∀ x, z x = Digit.binary e (f x) i

def gather (start : ℕ) (F : Bits n → Bits m) := ∀ i : Fin m,
  (∃ b, ∀ x, F x i = b) ∨ (∃ j, ∀ x, F x i = x j) ∨
    (start ≤ i.val ∧ digit (pool L) d (fun x => F x i))

/-- Cubic bit cost per record or arithmetic output bit. This accounts
for a logarithmic-square sorting network, comparisons, and word ALUs. -/
def Compiler (c : ℕ) : Prop :=
  ∀ {n d m start : ℕ} {I : Type} [Fintype I] {len : I → ℕ} (L : ∀ i, Segment n d (len i)),
    0 < n → 0 < d → (∀ i, len i < 2^d) →
    ∀ F : Bits n → Bits m, gather L start F →
      ∃ A : Boolean.Job n m,
        A.size ≤ c*(1+(∑ i, (len i+1))+(m-start))*d^3 ∧ ∀ x, A.program.answer A.output x = F x

end Fourier.Staircase.Profile.EdgeScan.Group
