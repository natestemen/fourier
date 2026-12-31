import Fourier.StaircasePortParity
import Fourier.ForcedGrid

/-!
# Local weights after cancelling the forced-mode shuffle

For the vertical orientation, an ordinary free mode uses only the
suffix of positive row changes at its key. Each forced input differs
from its partner by a single minus sign.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Tail
open DiagramWindow Boundary.Nodes VerticalPhase Exterior

variable {R S : YoungDiagram} (c : Compatible R S) {h : ℕ}

def view := (nodes c).physical (counts R.transpose S.transpose)

abbrev fixed := Fintype.card (window c).Forced

def r (x : (nodes c).Label) := (view c).B.gt ((view c).q x)
def l (h : ℕ) (y : (nodes c).Label) := col (view c).B h ((view c).p y)

theorem r_value (x : (nodes c).Label) :
    r c x = (gains R S (key c x) : ℤ) - losses R S (key c x+1) :=
  gt c _

theorem l_value (y : (nodes c).Label) (i : ℕ) (e : key c y = i+1) :
    l c h y = (gains R S (i+1) : ℤ) - losses R S i := by
  have bd : i < R.card+S.card := by have := active_bound (key_active c y); omega
  let j : Fin (R.card+S.card) := ⟨i,bd⟩
  have eq : (OrderDual.ofDual y).val = j.succ := Fin.ext e
  have hy : (view c).p y = some (-((R.rowLen i : ℤ) - i - 1)) := by
    change (nodes c).verticalCol y = _
    rw [verticalCol,eq,Fin.cases_succ]
    rfl
  rw [l,hy,col]
  simp only [flag,reduceCtorEq,↓reduceIte,mul_zero,zero_add,Option.elim_some]
  exact ge c _

theorem paired (w : (window c).Forced) :
    χ (l c h (colMap c (.inl w))) = (-1) * χ (r c (rowMap c (.inl w))) := by
  change χ (l c h w.val) = (-1) * χ (r c ((window c).wire w))
  rw [l_value c _ _ (wire_spec c w).2,r_value]
  obtain ⟨gap,debt⟩ := tied c w
  change χ _ = -1 * χ ((gains R S (wireRow c w) : ℤ) - losses R S (wireRow c w+1))
  rw [← gap,debt,Nat.cast_add,Nat.cast_one,sub_add_eq_sub_sub,sub_right_comm,drop,add]
  have step : χ 1 = -1 := by simpa using nat 1
  rw [step,sub_eq_add_neg,add]
  ring

theorem combine (b t f g : ℕ) (e : b + t = f) :
    χ ((g:ℤ) - t + b) = χ f * χ g := by
  rw [← e,Nat.cast_add,← add]
  have eq : (g:ℤ) - t + b + t + t = b+t+g := by ring
  rw [← twice ((g:ℤ) - t + b) t,eq]

def rowWeight (x : (window c).X) := gains R S (key c x.val)

def colWeight (k : ℕ) : WithTop (window c).Y → ℕ
  | none => k
  | some y => gains R S (key c y.val)

theorem row_fee (x : (window c).X) :
    χ (r c (rowMap c (.inr x)) + beforeRow c (key c x.val)) =
      χ (fixed c) * χ (rowWeight c x) := by
  change χ (r c x.val + _) = _
  rw [r_value,← free_row c x]
  exact combine _ _ _ _ (balance c _)

theorem star_cut : beforeRow c (key c (colMap c (.inr ⊤)) - 1) = 0 := by
  change beforeRow c (0-1) = 0
  simp [before_eq]

theorem col_fee (le : fixed c ≤ h) (y : WithTop (window c).Y) :
    χ (l c h (colMap c (.inr y)) + beforeRow c (key c (colMap c (.inr y))-1)) =
      χ (fixed c) * χ (colWeight c (residual c h) y) := by
  induction y using WithTop.recTopCoe with
  | top =>
    rw [star_cut,Nat.cast_zero,add_zero,← add,← Nat.cast_add]
    change χ (col (view c).B h none) = χ ((fixed c + (h-fixed c) : ℕ) : ℤ)
    rw [Nat.add_sub_of_le le]
    simp [col,flag]
  | coe y =>
    change χ (l c h y.val + beforeRow c (ordinaryRow c y)) = _
    rw [l_value c _ _ (ordinary_index c y),← ordinary_index]
    exact combine _ _ _ _ (balance c _)

end Fourier.Staircase.Port.Tail
