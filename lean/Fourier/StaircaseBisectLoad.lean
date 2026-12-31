import Fourier.StaircaseBisectSource

/-!
# Lifting the control program to the Young register

A single classical reversible permutation opens the Boolean history.
The tableau and the reflection scratch are spectators. Evaluating on
all coefficients at once gives the gate list for both preparation and
cleanup even when the controlling register is entangled with the tableau.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT Boolean Reversible Rotation Switch.Bank
open RectangleSchedule.UnitGrid.Chunks

variable {r k N : ℕ} (P : Program r k)

def change : Equiv.Perm (Bits (r+k)) where
  toFun := opened P
  invFun := execute (P.compute le_rfl).reverse
  left_inv := execute_reverse _
  right_inv w := by
    simpa only [List.reverse_reverse] using execute_reverse (P.compute le_rfl).reverse w

theorem change_fresh (x : Bits r) : change P (fresh k x) = P.values x :=
  opened_fresh P x

def load (n t N : ℕ) : Circuit (wires n t (r+k) N) :=
  onFront (Switch.Pair.tape (sizeBits n) t) 1
    (onFront 0 (Binary.width n N) P.openWord)

theorem load_price (n t N : ℕ) : (load P n t N).length ≤ 15*k := by
  rw [load,onFront_size,onFront_size]
  exact P.open_size

private theorem append_layout {q h : ℕ} (x : Bits q) (y : Bits h) :
    Fin.append x y = layout 0 x y := by
  funext i
  cases i using Fin.addCases
  · rw [Fin.append_left]; simp [layout]
  · rw [Fin.append_right]; simp [layout,show ¬q+_ < q by omega]

private theorem ket_layout {q : ℕ} (w : ℕ) (x : Bits q) :
    Switch.ket w x false = EuclideanSpace.basisFun _ ℂ (layout w x (fun _ : Fin 1 => false)) := by
  unfold Switch.ket
  congr 1
  funext i
  cases i using Fin.lastCases with
  | last => rw [join_last]; simp [layout]
  | cast i => rw [join_old]; simp [layout,fresh,i.isLt.not_ge]

theorem load_box (n t : ℕ) (u : Bits (r+k)) (v : Fin N → Contents.Cell) :
    eval (load P n t N) (Switch.Table.record n t u v) =
      Switch.Table.record n t (change P u) v := by
  have h : eval P.openWord (EuclideanSpace.basisFun _ ℂ u) =
      EuclideanSpace.basisFun _ ℂ (change P u) := eval_lower_basis _ _
  simp only [load,Switch.Table.record,ket_layout,Switch.Table.boxWord,append_layout]
  exact onFront_action (onFront_action h 0 _) _ _

def shift (v : Values (r+k) N) : Values (r+k) N :=
  fun u => v ((change P).symm u)

theorem shift_act (v : Values (r+k) N) (f : Bits (r+k) → GroupN N) :
    shift P (act f v) = act (f ∘ (change P).symm) (shift P v) := rfl

theorem load_value (n t : ℕ) (v : Values (r+k) N) :
    eval (load P n t N) (encode n t v) = encode n t (shift P v) := by
  simp only [encode,build,map_sum,map_smul,load_box,shift]
  symm
  rw [← Equiv.sum_comp (change P)]
  simp only [Equiv.symm_apply_apply]

end Fourier.Staircase.Bisection.Controls
