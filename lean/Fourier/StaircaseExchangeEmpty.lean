import Fourier.StaircaseExchangeCalls

/-!
# Eliding the extra empty carriers

An omitted chunk has exactly one legal shape and tableau. An extraction
on this chunk is just the transposition of blank and occupied in the
memory. The corresponding pivot is the identity, including off the
prepared state. These facts let the schedule omit recursive calls on
the overallocated side of a split.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Contents Young Secondary Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {n N j v x b : ℕ} {X : Type}

theorem no_cells {A : Shape n} (z : n = 0) (i k : Tableau A) : i = k := by
  subst n
  exact Tableau.ext fun i => Fin.elim0 i

def vacant (z : n = 0) : Shape n := ⟨⊥, z.symm⟩

theorem only_shape (z : n = 0) (A : Shape n) : A = vacant z :=
  Subtype.ext (YoungDiagram.ext (Finset.card_eq_zero.mp (A.property.trans z)))

theorem only_index (z : n = 0) (a b : Index n) : a = b := by
  obtain ⟨A,i⟩ := a
  obtain ⟨B,k⟩ := b
  have eq := (only_shape z A).trans (only_shape z B).symm
  subst B
  rw [no_cells z i k]

variable (z : n = 0) (s : (A : Shape n) → Tableau A)

def flag (a : Memory n) : Memory n :=
  match a with
  | none => some ⟨vacant z,s (vacant z)⟩
  | some _ => none

theorem twice_flag (a : Memory n) : flag z s (flag z s a) = a := by
  cases a with
  | none => rfl
  | some a => exact congrArg some (only_index z _ a)

theorem flag_save (A : Shape n) (a : Memory n) (i : Tableau A) :
    Carrier.save s A (a,i) = (flag z s a,i) := by
  cases a with
  | none =>
    apply Prod.ext
    · exact congrArg some (only_index z _ _)
    · exact no_cells z _ _
  | some a =>
    obtain ⟨B,k⟩ := a
    have eq := (only_shape z B).trans (only_shape z A).symm
    subst B
    rw [no_cells z k i,no_cells z i (s A)]
    simp [Carrier.save,Carrier.toggle,flag]

def flagGate : (Memory n → X → ℂ) →ₗ[ℂ] Memory n → X → ℂ where
  toFun u a := u (flag z s a)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem flag_shift {D : Action n X} (law : Law D) (u : Memory n → X → ℂ) :
    Carrier.Circuit.shift D (Carrier.save s) u = flagGate z s u := by
  refine copies_span D law _ _ ?_ u
  intro A J h a i
  rw [shift_copy _ _ h,flag_save z s]
  funext c
  have eq : c = flag z s a ↔ flag z s c = a :=
    (show Function.Involutive (flag z s) from twice_flag z s).eq_iff.symm
  change put _ _ c = put _ _ (flag z s c)
  by_cases h : c = flag z s a
  · rw [put,put,if_pos h,if_pos (eq.mp h)]
  · rw [put,put,if_neg h,if_neg (mt eq.mpr h)]

theorem empty_shift (z : n = 0) {D : Action n X} (law : Law D) (π : Reindex n Unit)
    (u : Unit → X → ℂ) : Carrier.Circuit.shift D π u = u := by
  refine copies_span D law _ LinearMap.id ?_ u
  intro A J h a i
  rw [shift_copy _ _ h,no_cells z (π A (a,i)).2 i]
  rfl

theorem empty_sweep (z : n = 0) (A : Shape n) (d e : ℕ → Strip.Orientation)
    (E : Bands.CutActions n X) (law : ∀ A l, Law (E A l)) (js : List ℕ)
    (u : Unit → X → ℂ) : Bands.cutSweep A d e E js u = u := by
  induction js with
  | nil => rfl
  | cons l js ih =>
    have small : Bands.area A l = 0 :=
      Nat.eq_zero_of_le_zero ((Reading.slice_le _ _ _ _).trans_eq (A.property.trans z))
    rw [Bands.cutSweep,List.foldl_cons,empty_shift small (law _ _)]
    exact ih

theorem empty_pivot (z : n = 0) (d e : ℕ → Strip.Orientation) (E : Bands.CutActions n X)
    (law : ∀ A l, Law (E A l)) (u : Memory n → X → ℂ) :
    Bands.pivot d e v E u = u := by
  funext a
  cases a with
  | none => rfl
  | some a => rw [Bands.pivot,empty_sweep z _ _ _ E law,put,if_pos rfl]

theorem site_law {D : Action N X} (law : Law D) {P : Plan N} (A : Shapes P v j)
    (xs : List Slot) (i : Chunks.Key j) (μ : Shape (Chunks.amount P v i)) (l : ℕ) :
    Law (site D A xs i μ l) := by
  unfold site atPosition
  split
  · exact law.restrict _
  · exact law.restrict 1

theorem skipped_turn {D : Action N X} (law : Law D) {P : Plan N}
    (hx : x ≤ b) (hv : 0 < v) (inside : Within x b P)
    {m : Chunks.File P v j} (full : Chunks.Full m) (f : Rule) (p : Profile)
    (xs : List Slot) (k : Name) (off : pad x b v k.1 ≤ k.2) (u : X → ℂ) :
    pivotAt D f p m full xs k u = u := by
  unfold pivotAt
  split
  next h =>
    let i : Chunks.Key j := (k.1,⟨k.2,h⟩)
    have z := inside.zero hx hv i off
    dsimp only
    rw [empty_pivot z _ _ _ (site_law law _ _ i)]
  · rfl

end Fourier.Staircase.Exchange
