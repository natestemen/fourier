import Fourier.StaircaseActiveGrid
import Fourier.StaircasePortCanonical

/-!
# Locating every free exterior mode using endpoint shapes

Row numbers are shifted up by one so that a zero word denotes an
empty slot. This includes the input star and the possible output
row zero. Positive column keys occur only at drops of the second
diagram. Positive row keys occur only at drops of the first.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Exterior Cauchy.Cuts.Runs.Move

/-- Descending distinct positive keys and trailing zeros. -/
structure Ordered {n : ℕ} (f : ℕ → Prop) (v : Fin n → ℕ) : Prop where
  sorted : Antitone v
  once : ∀ i j, 0 < v i → v i = v j → i = j
  keys : ∀ k, 0 < k → ((∃ i, v i = k) ↔ f k)

namespace Ordered
variable {I : Type} [LinearOrder I] [Fintype I] {n : ℕ} (f : I → ℕ)

def line (n : ℕ) (j : Fin n) :=
  if h : j.val < Fintype.card I then
    f (Fintype.orderIsoFinOfCardEq I rfl ⟨j.val,h⟩) + 1 else 0

def atRank (cap : Fintype.card I ≤ n) (i : I) : Fin n :=
  ((Fintype.orderIsoFinOfCardEq I rfl).symm i).castLE cap

theorem at_value (cap : Fintype.card I ≤ n) (i : I) :
    line f n (atRank cap i) = f i+1 := by
  simp only [line,atRank,Fin.val_castLE,dif_pos ((Fintype.orderIsoFinOfCardEq I rfl).symm i).isLt,
    Fin.eta,OrderIso.apply_symm_apply]

theorem entries (j : Fin n) :
    line f n j = 0 ∨ ∃ i : I, ((Fintype.orderIsoFinOfCardEq I rfl).symm i).val = j.val ∧
      line f n j = f i+1 := by
  unfold line
  split
  · next h => exact .inr ⟨Fintype.orderIsoFinOfCardEq I rfl ⟨j.val,h⟩,by rw [OrderIso.symm_apply_apply],rfl⟩
  · exact .inl rfl

theorem make (cap : Fintype.card I ≤ n) (anti : StrictAnti f) :
    Ordered (fun k => ∃ i, f i+1 = k) (line f n) where
  sorted := by
    intro i j le
    by_cases h : j.val < Fintype.card I
    · have e : i.val < Fintype.card I := lt_of_le_of_lt le h
      simp only [line,dif_pos h,dif_pos e]
      exact Nat.succ_le_succ (anti.antitone ((Fintype.orderIsoFinOfCardEq I rfl).monotone le))
    · rw [line,dif_neg h]
      exact Nat.zero_le _
  once i j pos eq := by
    obtain ⟨x,hx,e⟩ := (entries f i).resolve_left pos.ne'
    obtain ⟨y,hy,p⟩ := (entries f j).resolve_left (by omega)
    have same := anti.injective (Nat.succ.inj (e.symm.trans (eq.trans p)))
    exact Fin.ext (hx.symm.trans (same ▸ hy))
  keys k pos := by
    constructor
    · rintro ⟨j,e⟩
      obtain ⟨x,_,h⟩ := (entries f j).resolve_left (by omega)
      exact ⟨x,h.symm.trans e⟩
    · rintro ⟨i,rfl⟩
      exact ⟨atRank cap i,at_value f cap i⟩

end Ordered

variable {R S : YoungDiagram} (c : Compatible R S)

def column (y : WithTop (window c).Y) := key c (colMap c (.inr y))
def row (x : (window c).X) := key c x.val

def columnTest (R S : YoungDiagram) (k : ℕ) : Prop :=
  k = 0 ∨ S.rowLen k < R.rowLen (k-1) ∧ R.rowLen (k-1) ≤ S.rowLen (k-1)

def rowTest (R S : YoungDiagram) (k : ℕ) : Prop :=
  (k = 0 ∨ S.rowLen k < R.rowLen (k-1)) ∧ R.rowLen k ≤ S.rowLen k

theorem column_test (k : ℕ) : (∃ y, column c y = k) ↔ columnTest R S k := by
  cases k with
  | zero => exact iff_of_true ⟨⊤,rfl⟩ (.inl rfl)
  | succ i =>
    simp only [columnTest,Nat.succ_ne_zero,false_or,Nat.add_sub_cancel]
    constructor
    · rintro ⟨y,hy⟩
      have on := key_active c (colMap c (.inr y))
      rw [show key c (colMap c (.inr y)) = _ from hy] at on
      have ne : R.rowLen i ≠ S.rowLen i + 1 := fun e =>
        (window c).free_not_forced (windowWeights c) y
          ((marked_iff c false _).mpr ⟨i,e,hy⟩)
      exact ⟨on,by have := c i;omega⟩
    · rintro ⟨on,le⟩
      obtain ⟨u,hu⟩ := exists_key c (k := i+1) on
      obtain ⟨v|y,rfl⟩ := (colMap c).surjective u
      · obtain ⟨j,e,hj⟩ := (marked_iff c false v.val).mp v.property
        change key c v.val = j+1 at hj
        change key c v.val = i+1 at hu
        rw [show i = j by omega] at le
        omega
      · exact ⟨y,hu⟩

theorem row_test (k : ℕ) : (∃ x, row c x = k) ↔ rowTest R S k := by
  constructor
  · rintro ⟨x,rfl⟩
    have on : DiagramWindow.Active R S (row c x) := key_active c x.val
    have ne : R.rowLen (row c x) ≠ S.rowLen (row c x) + 1 := fun e =>
      x.property ((marked_iff c true _).mpr ⟨_,e,rfl⟩)
    refine ⟨?_,by have := c (row c x);omega⟩
    cases e : row c x with
    | zero => exact .inl rfl
    | succ k => rw [e] at on;exact .inr on
  · rintro ⟨ok,le⟩
    have on : DiagramWindow.Active R S k := by
      cases k with
      | zero => exact trivial
      | succ k => exact ok.resolve_left (Nat.succ_ne_zero _)
    obtain ⟨u,hu⟩ := exists_key c on
    refine ⟨⟨u,?_⟩,hu⟩
    intro marked
    obtain ⟨j,e,hj⟩ := (marked_iff c true u).mp marked
    change key c u = j at hj
    rw [hu.symm.trans hj] at le
    omega

theorem column_order {n : ℕ} (cap : Fintype.card (WithTop (window c).Y) ≤ n) :
    Ordered (fun k => columnTest R S (k-1)) (Ordered.line (column c) n) := by
  have h := Ordered.make (column c) cap (fun _ _ e => free_sorted c e)
  refine ⟨h.sorted,h.once,fun k pos => (h.keys k pos).trans ?_⟩
  rw [← column_test c]
  exact exists_congr fun _ => by omega

theorem row_order {n : ℕ} (cap : Fintype.card (window c).X ≤ n) :
    Ordered (fun k => rowTest R S (k-1)) (Ordered.line (row c) n) := by
  have h := Ordered.make (row c) cap (fun _ _ e => e)
  refine ⟨h.sorted,h.once,fun k pos => (h.keys k pos).trans ?_⟩
  rw [← row_test c]
  exact exists_congr fun _ => by omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
