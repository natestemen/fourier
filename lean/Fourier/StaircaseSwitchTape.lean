import Fourier.StaircaseOrder
import Fourier.StaircaseSwitchColumn

/-! Sorting the two box records and undoing the sort on either outgoing order. -/

namespace Fourier.Staircase.Switch
open CliffordT Rotation Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic
open Reversible Synthesis

structure Pair (n w : ℕ) extends Rails n (w+w) where
  enable : Fin n
  left_free : ∀ i, enable ≠ left i
  right_free : ∀ i, enable ≠ right i

namespace Pair
open Wires

variable {n w m : ℕ} (a : Pair n w)

def ports : Wires n w :=
  ⟨a.enable,fun i => a.left (i.castAdd w),fun i => a.left (i.natAdd w),
    fun i => a.right (i.castAdd w),fun i => a.right (i.natAdd w)⟩

def delta (x : Bits n) : ℤ := (a.ports.cross x : ℤ) - a.ports.other x

theorem swapped {x y : Bits n} (h : a.Exchanged x y) :
    a.delta y = -a.delta x ∧ y a.enable = x a.enable := by
  have first : a.ports.cross y = a.ports.other x := by
    unfold cross other
    congr 1 <;> apply congrArg Boolean.Compare.value <;> funext i
    · exact h.left _
    · exact h.right _
  have second : a.ports.other y = a.ports.cross x := by
    unfold other cross
    congr 1 <;> apply congrArg Boolean.Compare.value <;> funext i
    · exact h.right _
    · exact h.left _
  exact ⟨by rw [delta,delta,first,second]; ring, h.rest _ a.left_free a.right_free⟩

abbrev tape (w t : ℕ) := tapeSize (k₄ w) (w+1) (angleBits t)

theorem fits (w t : ℕ) : k₃ w ≤ tape w t :=
  (extent_ge _ (w+1) (w+1)).trans ((Nat.le_add_right _ 2).trans (prob_ge _ _ _ _ _))

def order (m : ℕ) (fit : k₃ w ≤ m) : Circuit (n+m+1) :=
  lower (a.ports.diff.program.oracle fit (fun _ : Fin 1 => a.ports.diff.flag)) ++
  lower (a.swap m)

theorem order_price (fit : k₃ w ≤ m) :
    (a.order m fit).length ≤ 30*k₃ w + 1 + 17*(w+w) := by
  rw [order,List.length_append,← bill_eq_length (a.swap m),a.toRails.cost]
  exact Nat.add_le_add_right (Program.oracle_gates_le _ _ _) _

private theorem fresh_layout (m : ℕ) (x : Bits n) (b : Bits 1) :
    layout m x b = join (fresh m x) b := by
  funext i
  cases i using Fin.lastCases with
  | last => rw [join_last]; simp [layout]
  | cast i => rw [join_old]; simp [layout,fresh,i.isLt.not_ge]

theorem open_pair (fit : k₃ w ≤ m) {x y : Bits n} (h : a.Exchanged x y) :
    eval (a.order m fit) (ket m x false) =
      ket m (if a.delta x < 0 then y else x) (decide (a.delta x < 0)) := by
  have bit : a.ports.diff.program.addAnswer (fun _ : Fin 1 => a.ports.diff.flag)
      x (fun _ => false) = fun _ => decide (a.delta x < 0) := by
    funext j
    simp only [Program.addAnswer,Program.answer,a.ports.order_bit,Bool.false_xor,delta,
      sub_neg,Nat.cast_lt]
  rw [order,eval_append,ket,← fresh_layout,Program.oracle_basis,bit,fresh_layout,
    eval_lower_basis,a.toRails.execute_swap h]
  simp [ket]

/- Width t is the precision request for this whole switch, including
the two passes through the order computation. -/
variable (K : Routine) (t : ℕ)

def rotate : Circuit (n+tape w t+1) :=
  word K a.enable a.ports.square.program numerator a.ports.denominator t

noncomputable def reflection : Unitary (n+tape w t+1) :=
  ideal a.enable a.ports.square.program numerator a.ports.denominator t

def circuit : Circuit (n+tape w t+1) :=
  a.order _ (fits w t) ++ a.rotate K t ++ CliffordT.reverse (a.order _ (fits w t))

noncomputable def exactGate : Unitary (n+tape w t+1) :=
  let U := eval (a.order _ (fits w t))
  (U.trans (a.reflection t)).trans U.symm

private theorem conjugate {d : ℕ} (u v : Circuit d) (T : Unitary d) (δ : ℝ)
    (h : Close v T δ) : Close (u ++ v ++ CliffordT.reverse u)
      (((eval u).trans T).trans (eval u).symm) δ := by
  intro ψ
  rw [eval_append,eval_reverse,eval_append]
  change dist ((eval u).symm _) ((eval u).symm _) ≤ _
  rw [(eval u).symm.isometry.dist_eq,← (eval u).norm_map ψ]
  exact h _

theorem closes : Close (a.circuit K t) (a.exactGate t) (tol t) := by
  have f := Switch.close K a.enable a.ports.square.program
    (numerator (w := w)) a.ports.denominator t
  exact conjugate (a.order _ (fits w t)) _ _ _ f

theorem approx (ψ : State (n+tape w t+1)) :
    dist (eval (a.circuit K t) ψ) (a.exactGate t ψ) ≤ tol t * ‖ψ‖ := by
  exact a.closes K t ψ

theorem cost :
    (a.circuit K t).length ≤ 2*(30*k₃ w + 1 + 17*(w+w)) + gates K (k₄ w) (w+1) t := by
  rw [circuit,List.length_append,List.length_append,reverse_length]
  have e := a.order_price (fits w t)
  have r : (a.rotate K t).length ≤ gates K (k₄ w) (w+1) t :=
    length K a.enable a.ports.square.program numerator a.ports.denominator t
  omega

end Pair
end Fourier.Staircase.Switch
