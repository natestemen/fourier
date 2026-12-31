import Fourier.StaircaseExchangeArrayControl

/-!
# Coherent virtual sweeps, forwards and backwards

A sector can include all the earlier fillings as well as the two
endpoint labels. The input family may have arbitrary amplitudes
across these sectors. An ordered local ribbon action is required at
each active cell. No hypothesis is made on a whole rectangle.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Array
open RectangleSchedule RectangleSchedule.Geometry CliffordT

variable {ι : Type} [Fintype ι] {E : ι → Type} [∀ i, NormedAddCommGroup (E i)]
    [∀ i, NormedSpace ℂ (E i)] {n c q : ℕ} {R : Control E n}

structure Panel (R : Control E n) (c q : ℕ) where
  g : ι → Geometry
  lcap : ∀ i, R.left i ≤ c
  rcap : ∀ i, R.right i ≤ c
  signs : ∀ i, (g i).Opposite (R.left i+R.right i) q
  ket : ∀ i, (g i).Kets (R.left i+R.right i) (E i)
  action : ∀ i, Actions (signs i) (ket i) (R.ideal i)

namespace Panel
variable (P : Panel R c q)

abbrev Source := ∀ i, (P.g i).Ends × (P.g i).OpenInput (R.left i+R.right i) q → ℂ
abbrev Target := ∀ i, (P.g i).Ends × (P.g i).OpenOutput (R.left i+R.right i) q → ℂ
abbrev Ends := ∀ i, (P.g i).Ends

def forward (x : P.Source) : P.Target := fun i => onEnds (P.signs i) (x i)
def backward (y : P.Target) : P.Source := fun i => (onEnds (P.signs i)).symm (y i)

def beginAt (e : P.Ends) (x : P.Source) : Space E :=
  fun i => encode (P.ket i) (initial (R.left i+R.right i) q) (cells (R.left i+R.right i) q)
    (fun a => x i (e i,a))

def endAt (e : P.Ends) (y : P.Target) : Space E :=
  fun i => encode (P.ket i) (finalPath (R.left i+R.right i) q) [] (fun a => y i (e i,a))

theorem action_eq (e : P.Ends) (x : P.Source) :
    R.logical (order c q) (P.beginAt e x) = P.endAt e (P.forward x) := by
  funext i
  rw [Control.logical,order_filter (P.lcap i) (P.rcap i)]
  exact ordered_rectangle (P.signs i) (P.ket i) (R.ideal i) (P.action i)
    (fun a => x i (e i,a))

theorem action_symm (e : P.Ends) (y : P.Target) :
    R.logical (order c q) (P.beginAt e (P.backward y)) = P.endAt e y := by
  rw [action_eq,show P.forward (P.backward y) = y by
    funext i; exact (onEnds (P.signs i)).apply_symm_apply _]

variable {gates : Slot → Circuit n} {δ : ℝ}

theorem emit_error (ok : R.Checks gates (order c q) δ) (pos : 0 ≤ δ)
    (e : P.Ends) (x : P.Source) :
    ‖eval (emit gates (order c q)) (R.pack (P.beginAt e x)) -
      R.pack (P.endAt e (P.forward x))‖ ≤
        (2*c*q : ℕ)*δ*‖R.pack (P.beginAt e x)‖ := by
  rw [← action_eq,← order_length]
  exact ok.error pos _

theorem read_error (ok : R.Checks gates (order c q) δ) (pos : 0 ≤ δ)
    (e : P.Ends) (y : P.Target) :
    ‖eval (reverse (emit gates (order c q))) (R.pack (P.endAt e y)) -
      R.pack (P.beginAt e (P.backward y))‖ ≤
        (2*c*q : ℕ)*δ*‖R.pack (P.endAt e y)‖ := by
  rw [← action_symm,← order_length]
  exact ok.inverse pos _

end Panel
end Fourier.Staircase.Exchange.Array
