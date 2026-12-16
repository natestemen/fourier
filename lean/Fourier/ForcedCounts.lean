import Fourier.ForcedRows

/-!
# Computing the two signs from one list of tied row intervals

The input star has cutoff zero. A selected ordinary input with key
i+1 and a selected output with key i both count tied rows before i.
Every cutoff may be added to the public list of interval endpoints.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open Exterior Exterior.Split Finset Ribbon.Sweep
variable {R S : YoungDiagram} (c : Compatible R S)

abbrev rowMap := (window c).splitRows (windowNodes c)
abbrev colMap := (window c).rankedCols (windowNodes c) (windowWeights c)

theorem row_sorted : StrictMono (fun w => rowMap c (.inl w)) := by
  intro i j h
  change key c j.val < key c i.val at h
  rw [(wire_spec c j).2,(wire_spec c i).2] at h
  exact Nat.succ_lt_succ_iff.mp h

theorem free_sorted : StrictMono (fun j => colMap c (.inr j)) := by
  intro i j h
  induction i using WithTop.recTopCoe with
  | top => exact (not_top_lt h).elim
  | coe i =>
    induction j using WithTop.recTopCoe with
    | top =>
      refine lt_of_le_of_ne ((nodes c).star_last i.val) ?_
      intro he
      change i.val = (nodes c).interlaced.star at he
      exact i.property.2 (by rw [he]; rfl)
    | coe j => exact (show i < j from WithTop.coe_lt_coe.mp h)

def beforeRow (i : ℕ) := ((tiedRows c).filter (· < (i : ℤ))).card

theorem before_eq (i : ℕ) :
    beforeRow c i = #{w | wireRow c w < i} := by
  unfold beforeRow tiedRows
  have inj : Function.Injective (fun w => (wireRow c w : ℤ)) :=
    Nat.cast_injective.comp (wire_injective c)
  rw [filter_image,card_image_of_injective _ inj]
  simp only [Nat.cast_lt]

theorem out_count (a : (nodes c).Label) :
    above (rowMap c) a = beforeRow c (key c a) := by
  rw [before_eq]
  rfl

theorem in_count (a : (nodes c).Label) :
    above (colMap c) a = beforeRow c (key c a - 1) := by
  rw [before_eq]
  unfold above
  refine congrArg card (filter_congr fun i _ => ?_)
  change key c i.val < key c a ↔ _
  rw [(wire_spec c i).2]
  omega

variable {k : ℕ} (u : Fin k → ℕ)

def sites := cuts (tiedRows c) ∪ univ.image (fun i => (u i : ℤ))

theorem sites_bound : (sites c u).card ≤
    2*(1 + Nat.sqrt (2*R.card) + Nat.sqrt (2*S.card)) + k := by
  refine (card_union_le _ _).trans (Nat.add_le_add (tie_bound c) ?_)
  exact card_image_le.trans (by simp)

def prefixSign := (-1 : ℂ) ^ ∑ j, prior (sites c u) (tiedRows c) (u j)

theorem prefixSign_eq : prefixSign c u = (-1 : ℂ) ^ ∑ i, beforeRow c (u i) := by
  refine congrArg ((-1 : ℂ) ^ ·) (sum_congr rfl fun j _ => ?_)
  exact (prefix_sum (J := sites c u) (A := tiedRows c) subset_union_left
    (mem_union_right _ (mem_image.mpr ⟨j,mem_univ _,rfl⟩))).symm

variable {h : ℕ} (le : Fintype.card (window c).Forced ≤ h)

def outKeys (Q : (window c).Out h) :=
  fun j => key c (word ((window c).freeOut (windowNodes c) le Q) j).val

def inKeys (P : (window c).In h) :=
  fun j => key c (colMap c (.inr (word
    ((window c).freeIn (windowNodes c) (windowWeights c) le P) j))) - 1

theorem out_parity (Q : (window c).Out h) :
    (window c).outSign (windowNodes c) Q = prefixSign c (outKeys c le Q) := by
  rw [prefixSign_eq]
  let a := (window c).fullOut (windowNodes c) h Q
  have sorted : StrictMono (fun i => rowMap c (.inr i)) := fun _ _ h => h
  refine (phase_count _ a (row_sorted c) sorted).trans ?_
  exact congrArg ((-1 : ℂ) ^ ·) (sum_congr rfl (fun _ _ => out_count c _))

theorem in_parity (P : (window c).In h) :
    (window c).inSign (windowNodes c) (windowWeights c) P = prefixSign c (inKeys c le P) := by
  rw [prefixSign_eq]
  let a := (window c).fullIn (windowNodes c) (windowWeights c) h P
  have sorted : StrictMono (fun i => colMap c (.inl i)) := fun _ _ h => h
  refine (phase_count _ a sorted (free_sorted c)).trans ?_
  exact congrArg ((-1 : ℂ) ^ ·) (sum_congr rfl (fun _ _ => in_count c _))

end Fourier.DiagramWindow
