import Fourier.StaircaseProfileLane

/-!
# Private sizes on a public pair of disjoint lanes

The first slot of each nonempty public line is reserved even for
active length zero. Its size field is addressed independently of
the input. This allows one fixed bank to prepare both the original
permutations and their restrictions to unmatched positions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Boolean.Compare CliffordT.Synthesis Young Strip

variable {m h q n j : ℕ} {r : ℕ → ℕ}

namespace Lane
variable (L : Lane m h n r)

def head : Fin n ↪ Fin h where
  toFun i := L.index i.val i.isLt
  inj' i j e := by
    rcases lt_trichotomy i.val j.val with lt|eq|gt
    · exact absurd e (L.disjoint _ _ i.isLt j.isLt lt _ _)
    · exact Fin.ext eq
    · exact absurd e.symm (L.disjoint _ _ j.isLt i.isLt gt _ _)

def set (k : ℕ → ℕ) (z : Fields m h) : Fields m h :=
  Function.extend L.head (fun i => Digit.binary _ (k i.val)) z

theorem sizes (k : ℕ → ℕ) (fits : ∀ i < n, k i ≤ r i) (z : Fields m h) :
    L.Sizes k (L.set k z) := by
  intro i hi
  refine ⟨?_,fits i hi⟩
  change value (L.set k z (L.head ⟨i,hi⟩)) = _
  rw [set,L.head.injective.extend_apply]
  exact Digit.binary_value _ _ ((fits i hi).trans_lt (L.cap i hi))

end Lane

structure Pair (m h : ℕ) (n : Bool → ℕ) (slots : Bool → ℕ → ℕ) where
  bank : ∀ c, Lane m h (n c) (slots c)
  apart : ∀ i j (hi : i < n true) (hj : j < n false) u v,
    (bank true).part i hi u ≠ (bank false).part j hj v

end Fourier.Staircase.Profile.Factor
