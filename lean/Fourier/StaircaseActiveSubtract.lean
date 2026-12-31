import Fourier.StaircaseActiveRanks

/-!
# Computing active widths by a single pass over hit wires

A saved ripple subtracts one bit as the borrow input at each step.
The clean check bit already present on the pending register supplies
the zero operand. This is an exact Boolean program with a fixed loop
bound, including when an entire bank is empty.
-/

namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT
open CliffordT.Boolean.Compare (value value_lt)
open CliffordT.Boolean.Arithmetic (ripple Word ripple_sub)
open Port.Join

variable {n w k : ℕ} (zero : Fin n)

def step (A : Boolean.Job n w) (i : Fin n) : Boolean.Job n w :=
  let r := ripple true A.program (i.castAdd A.size) w A.output (fun _ => zero.castAdd A.size)
  ⟨A.size + 5*w,r.program,r.digits⟩

theorem zeros (w : ℕ) : value (fun _ : Fin w => false) = 0 := by
  induction w with
  | zero => rfl
  | succ w ih => rw [value];exact ih

variable (x : Bits n) (clean : x zero = false)
include clean

theorem step_value (A : Boolean.Job n w) (i : Fin n)
    (room : (x i).toNat ≤ value (answer A x)) :
    value (answer (step zero A i) x) + (x i).toNat = value (answer A x) := by
  let a := (i.castAdd A.size)
  let z : Word w (n+A.size) := fun _ => zero.castAdd A.size
  have hz : Boolean.Arithmetic.read A.program z x = 0 := by
    have hh : A.program.values x ∘ z = (fun _ : Fin w => false) :=
      funext fun _ => (Port.Join.old A.program x zero).trans clean
    rw [Boolean.Arithmetic.read,hh,zeros]
  let r := ripple true A.program a w A.output z
  have h : value (answer A x) + 2^w * r.high x =
      value (answer (step zero A i) x) + Boolean.Arithmetic.read A.program z x + (A.program.values x a).toNat :=
    ripple_sub _ _ _ _ _
  have e : A.program.values x a = x i := Port.Join.old _ _ _
  rw [hz,Nat.add_zero,e] at h
  have lt := value_lt (answer (step zero A i) x)
  by_cases c : 0 < r.high x
  · have := Nat.le_mul_of_pos_right (2^w) c
    omega
  · rw [Nat.eq_zero_of_not_pos c,Nat.mul_zero,Nat.add_zero] at h
    exact h.symm

omit clean in
def subtract (start : Fin w → Fin n) : (k : ℕ) → (Fin k → Fin n) → Boolean.Job n w
  | 0, _ => ⟨0,.nil,start⟩
  | k+1, f => step zero (subtract start k (f ∘ Fin.castSucc)) (f (Fin.last k))

variable (start : Fin w → Fin n) (f : Fin k → Fin n)

omit clean in
theorem size : (subtract zero start k f).size = k*(5*w) := by
  induction k with
  | zero => simp [subtract]
  | succ k ih =>
    rw [Nat.succ_mul k (5*w),subtract]
    exact congrArg (· + 5*w) (ih _)

theorem count (room : weight (x ∘ f) ≤ value (x ∘ start)) :
    value (answer (subtract zero start k f) x) + weight (x ∘ f) = value (x ∘ start) := by
  induction k with
  | zero => simp only [weight,Finset.univ_eq_empty,Finset.sum_empty,Nat.add_zero];rfl
  | succ k ih =>
    have h : weight (x ∘ f) = weight (x ∘ (f ∘ Fin.castSucc)) + (x (f (Fin.last k))).toNat :=
      Fin.sum_univ_castSucc _
    rw [h] at room ⊢
    specialize ih (f ∘ Fin.castSucc) (by omega)
    rw [subtract,Nat.add_comm (weight _),← Nat.add_assoc,step_value zero x clean _ _ (by omega),ih]

theorem result {m : ℕ} (room : m + weight (x ∘ f) = value (x ∘ start)) :
    answer (subtract zero start k f) x = Digit.binary w m := by
  have h := count zero x clean start f (by omega)
  apply Digit.value_injective
  rw [Digit.binary_value _ _ (by have := value_lt (x ∘ start);omega)]
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
