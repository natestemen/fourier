import Fourier.StaircaseWeightFourier
import Mathlib.Data.Fin.Tuple.Sort

/-!
# Stable grouping of the two axes

The sorting permutation maps each original label to its physical destination.
Equal-key labels keep their relative order. In particular any consecutive
band with a single key occupies a translated, consecutive interval after
the move and sees the same processed positions along that interval.
-/

noncomputable section
namespace Fourier.Staircase.Cut
open Young

variable {n : ℕ} {α : Type} [LinearOrder α]

def stable (f : Fin n → α) := (Tuple.sort f).symm

theorem stable_order (f : Fin n → α) (i j : Fin n) :
    stable f i < stable f j ↔ f i < f j ∨ (f i = f j ∧ i < j) := by
  rw [← (Tuple.graphEquiv₂ f).lt_iff_lt, Tuple.graphEquiv₂_apply,
    Tuple.graphEquiv₂_apply,stable,Equiv.apply_symm_apply,Equiv.apply_symm_apply]
  exact Prod.Lex.lt_iff

/-- No other label can be inserted between consecutive equal keys. -/
theorem stable_next (f : Fin n → α) {i j : Fin n} (adj : i.val+1 = j.val)
    (eq : f i = f j) : (stable f i).val + 1 = (stable f j).val := by
  have pos := (stable_order f i j).mpr (Or.inr ⟨eq,by omega⟩)
  by_contra ne
  let p : Fin n := ⟨(stable f i).val + 1,by omega⟩
  obtain ⟨u,hu⟩ := (stable f).surjective p
  have h := (stable_order f i u).mp (by rw [hu]; exact Nat.lt_succ_self _)
  have k := (stable_order f u j).mp (by rw [hu]; change (stable f i).val+1 < _; omega)
  have ia : f i ≤ f u := h.elim (fun l => l.le) (fun l => l.1.le)
  have ja : f u ≤ f i := eq.symm ▸ k.elim (fun l => l.le) (fun l => l.1.le)
  have h₁ := (h.resolve_left (not_lt.mpr ja)).2
  have h₂ := (k.resolve_left (not_lt.mpr (eq ▸ ia))).2
  omega

/-- A band of any length retains the original offset of every local position. -/
theorem stable_interval (f : Fin n → α) {i j : Fin n} (ij : i ≤ j)
    (eq : ∀ t : Fin n, i ≤ t → t ≤ j → f t = f i) :
    (stable f i).val + (j.val-i.val) = (stable f j).val := by
  rcases j with ⟨j,hj⟩
  change i.val ≤ j at ij
  induction j,ij using Nat.le_induction with
  | base => simp
  | succ j h ih =>
    let l : Fin n := ⟨j,by omega⟩
    have step := stable_next f (i := l) (j := ⟨j+1,hj⟩) rfl
      ((eq _ h (by simp [l])).trans (eq _ (show i.val ≤ j+1 by omega) le_rfl).symm)
    have hi := ih l.isLt (fun t ht ht' => eq t ht (show t.val ≤ j+1 from Nat.le_trans ht' (Nat.le_succ j)))
    change (stable f i).val + (j - i.val) = (stable f l).val at hi
    simp only
    omega

variable (r c : Fin n → ℕ)

def sorted : Branch n where
  image := stable (OrderDual.toDual ∘ r)
  domain := stable c
  keys := {
    row := fun i => if h : i < n then r (Tuple.sort (OrderDual.toDual ∘ r) ⟨i,h⟩) else 0
    col := fun i => if h : i < n then c (Tuple.sort c ⟨i,h⟩) else 0
    down := by
      intro i j ij hj
      rw [dif_pos (ij.trans_lt hj),dif_pos hj]
      exact Tuple.monotone_sort (OrderDual.toDual ∘ r)
        (show (⟨i,ij.trans_lt hj⟩ : Fin n) ≤ ⟨j,hj⟩ from ij)
    up := by
      intro i j ij hj
      rw [dif_pos (ij.trans_lt hj),dif_pos hj]
      exact Tuple.monotone_sort c (show (⟨i,ij.trans_lt hj⟩ : Fin n) ≤ ⟨j,hj⟩ from ij)
  }

theorem sorted_row (i : Fin n) :
    (sorted r c).keys.row ((sorted r c).image i) = r i := by
  simp only [sorted,stable,dif_pos (Fin.isLt _),Fin.eta,Equiv.apply_symm_apply]

theorem sorted_col (i : Fin n) :
    (sorted r c).keys.col ((sorted r c).domain i) = c i := by
  simp only [sorted,stable,dif_pos (Fin.isLt _),Fin.eta,Equiv.apply_symm_apply]

/-- Exactly the intended original pairs are processed before the pivot. -/
theorem sorted_first (i j : Fin n) :
    (((sorted r c).image i).val,((sorted r c).domain j).val) ∈ (sorted r c).keys.before ↔
      c j < r i := by
  rw [Keys.before,List.mem_filter,RectangleSchedule.mem_cells]
  simp only [Keys.first,sorted_row,sorted_col,decide_eq_true_eq,
    Fin.isLt,true_and,and_self]

end Fourier.Staircase.Cut
