import Fourier.ReadingCaps

/-!
# Greedy subdivision into public slab slots

Each step takes the longest interval whose cell count fits. If a slot
does not finish the band, its mass is greater than half the budget.
The same recurrence pads all unused slots by zero length. The proof
uses the actual table of line lengths, with no regularity hypothesis
on the shape other than its size.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading

namespace Packing
open Finset
variable {i j u L J : ℕ} (f : ℕ → ℕ)

def choices (u L i : ℕ) :=
  (range (L+1)).filter fun k => i ≤ k ∧ f k ≤ f i + u

theorem legal (u : ℕ) (hi : i ≤ L) : i ∈ choices f u L i :=
  mem_filter.mpr ⟨mem_range.mpr (by omega),le_rfl,by omega⟩

def nextLine (u L i : ℕ) :=
  if hi : i ≤ L then (choices f u L i).max' ⟨i,legal f u hi⟩ else L

theorem step (u : ℕ) (hi : i ≤ L) :
    i ≤ nextLine f u L i ∧ nextLine f u L i ≤ L ∧ f (nextLine f u L i) ≤ f i + u := by
  have h : nextLine f u L i ∈ choices f u L i := by
    rw [nextLine,dif_pos hi]
    exact max'_mem _ _
  obtain ⟨a,c,d⟩ := mem_filter.mp h
  exact ⟨c,Nat.le_of_lt_succ (mem_range.mp a),d⟩

theorem greedy (hi : i ≤ L) (lt : nextLine f u L i < L) :
    f i + u < f (nextLine f u L i + 1) := by
  by_contra! e
  have he : nextLine f u L i + 1 ∈ choices f u L i :=
    mem_filter.mpr ⟨mem_range.mpr (by omega),(step f u hi).1.trans (Nat.le_succ _),e⟩
  have bad : nextLine f u L i + 1 ≤ nextLine f u L i := by
    conv_rhs => rw [nextLine,dif_pos hi]
    exact le_max' _ _ he
  omega

def cut (u L : ℕ) : ℕ → ℕ
  | 0 => 0
  | j+1 => nextLine f u L (cut u L j)

theorem bound (u L j : ℕ) : cut f u L j ≤ L := by
  induction j with
  | zero => exact Nat.zero_le _
  | succ j ih => exact (step f u ih).2.1

theorem monotone (u L : ℕ) : Monotone (cut f u L) :=
  monotone_nat_of_le_succ fun j => (step f u (bound f u L j)).1

theorem fits (u L j : ℕ) : f (cut f u L (j+1)) ≤ f (cut f u L j) + u :=
  (step f u (bound f u L j)).2.2

variable (small : ∀ i, 2*f (i+1) ≤ 2*f i+u)

include small in
theorem heavy (lt : cut f u L (j+1) < L) :
    2*f (cut f u L j) + u < 2*f (cut f u L (j+1)) := by
  rw [cut] at lt ⊢
  have h := greedy f (bound f u L j) lt
  have := small (nextLine f u L (cut f u L j))
  omega

include small in
theorem progress (lt : cut f u L j < L) :
    j*u ≤ 2*f (cut f u L j) := by
  induction j with
  | zero => simp
  | succ j ih =>
    have h := heavy f small lt
    have p := ih ((monotone f u L (Nat.le_succ j)).trans_lt lt)
    rw [Nat.succ_mul]
    omega

include small in
theorem finish (mass : ∀ i, f i ≤ u*J) : cut f u L (2*J+1) = L := by
  by_contra ne
  have lt := lt_of_le_of_ne (bound f u L _) ne
  have h := heavy f small lt
  have p := progress f small ((monotone f u L (Nat.le_succ (2*J))).trans_lt lt)
  have m := mass (cut f u L (2*J+1))
  rw [Nat.mul_assoc,Nat.mul_comm J u] at p
  omega

end Packing

open Strip
variable {b n j : ℕ} (A : Shape n)

def lines (w j : ℕ) := max (H j) (V w j)

theorem block_full (bound : n ≤ b) (j : ℕ) :
    offset (direction b j) (block A j) (lines b j) = (block A j).card := by
  apply congrArg Finset.card
  apply Finset.filter_true_of_mem
  intro a ha
  have he := inside_block A bound ha
  unfold direction
  split <;> simp only [line,lines] <;> omega

def cumulative (w j : ℕ) := offset (direction w j) (block A j)

def mark (b j : ℕ) := Packing.cut (cumulative A (Layout.w b) j) (Layout.u b) (lines (Layout.w b) j)

theorem marks_mono (b j : ℕ) : Monotone (mark A b j) := Packing.monotone _ _ _

theorem marks_all (sch : Layout.Schedule b) (fit : n ≤ Layout.w b) (j : ℕ) :
    mark A b j (2*Layout.J (Layout.t b)+1) = lines (Layout.w b) j := by
  refine Packing.finish _ ?_ ?_
  · intro i
    unfold cumulative
    rw [offset_next]
    have := half_item A sch fit j i
    omega
  · intro i
    exact (offset_le _ _ _).trans ((slice_le _ _ _ _).trans
      (A.property.trans_le (fit.trans sch.cover)))

end Fourier.Contents.Reading
