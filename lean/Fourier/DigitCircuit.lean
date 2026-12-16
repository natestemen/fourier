import Fourier.DigitSequence

/-!
# A literal uniform-digit circuit at dyadic precision

Each level computes its exact child counts, emits a probability rotation
and uncomputes the full tape. The next lower bit uses precisely the same
physical scratch interval. A digit with m bits costs O((m+p+1)^6) gates
at error 2^(-p), including the inverse word.
-/

namespace Fourier.CliffordT.Digit
open Rotation Synthesis Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Layout

variable {n k j m : ℕ} (K : Routine)

private theorem prob_block (p : Program n k) (enable : Fin (n+k))
    (A B : Word (2*j) (n+k)) (t : ℕ) :
    let b := angleBits t
    Block n (tapeSize k j b)
      (Probability.compile K p enable A B b (incrementBits t b)) (Probability.goal p enable A B b)
      (tol t) (30*(k + 2100*(j+b+1)^2) + K.slotCoefficient*(t+1)^5) := by
  have h := Probability.slot_bound K p enable A B t
  let s := tape p enable A B (angleBits t)
  exact ⟨h.price,h.err,fun ψ e => (h.clean ψ e).1,fun ψ e => (h.clean ψ e).2,
    Digit.ideal_clean s.program s.digits _ _⟩

private theorem prob_angle (p : Program n k) (enable : Fin (n+k))
    (A B : Word (2*j) (n+k)) (b : ℕ) :
    ∀ x ψ, pair (fresh (tapeSize k j b) x) (Probability.goal p enable A B b ψ) =
      rot (physical p enable A B x) (pair (fresh (tapeSize k j b) x) ψ) :=
  Rotation.ideal_clean (tape p enable A B b).program (tape p enable A B b).digits _ _

def precision (m p : ℕ) := p + ceilLog m
def bits (m p : ℕ) := angleBits (precision m p)
def scratch (m p : ℕ) := tapeSize (countEnd m) (m+1) (bits m p)
def levelCost (m p : ℕ) :=
  30*(countEnd m + 2100*(m+1 + bits m p + 1)^2) + K.slotCoefficient*(precision m p+1)^5
def digitCost (m p : ℕ) := m * levelCost K m p

theorem precision_bound (m p : ℕ) : precision m p ≤ p+m := by
  unfold precision
  exact Nat.add_le_add_left (ceilLog_le_iff.mpr Nat.lt_two_pow_self.le) _

theorem allowance (m p : ℕ) : m * tol (precision m p) ≤ tol p := by
  have h : (m:ℝ) ≤ 2^ceilLog m := by exact_mod_cast ceilLog_cover m
  rw [precision,tol,tol,pow_add,mul_one_div,div_le_div_iff₀ (by positivity) (by positivity)]
  linarith [mul_le_mul_of_nonneg_left h (by positivity : (0:ℝ) ≤ 2^p)]

private theorem work_bound (m p : ℕ) :
    countEnd m + 2100*(m+1 + bits m p + 1)^2 ≤ 33700*(m+p+1)^2 := by
  have t := precision_bound m p
  have u : m+1 + bits m p + 1 ≤ 4*(m+p+1) := by unfold bits angleBits; omega
  have v := Nat.pow_le_pow_left u 2
  rw [count_size]
  nlinarith [show m+p+1 ≤ (m+p+1)^2 from le_self_pow₀ (by omega) (by decide)]

theorem scratch_bound (m p : ℕ) : scratch m p ≤ 33700*(m+p+1)^2 :=
  (tape_bound _ _ _).trans (work_bound _ _)

theorem cost_bound (m p : ℕ) :
    digitCost K m p ≤ (1011000 + K.slotCoefficient)*(m+p+1)^6 := by
  have h₁ := work_bound m p
  have h₂ : precision m p+1 ≤ m+p+1 := by have := precision_bound m p; omega
  have h₃ : (m+p+1)^2 ≤ (m+p+1)^5 := Nat.pow_le_pow_right (by omega) (by decide)
  unfold digitCost levelCost
  calc
    _ ≤ (m+p+1)*(30*(33700*(m+p+1)^5) + K.slotCoefficient*(m+p+1)^5) := by
      exact Nat.mul_le_mul (by omega) (Nat.add_le_add
        (Nat.mul_le_mul_left _ (h₁.trans (Nat.mul_le_mul_left _ h₃)))
        (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h₂ _)))
    _ = _ := by ring

namespace Request
variable (q : Request n m) (p : ℕ) (i : Fin m)

def level : Circuit (n+scratch m p+1) :=
  let t := precision m p
  let b := angleBits t
  place (wiring (scratch m p) (q.digit i)).toEmbedding
    (Probability.compile (j := m+1) K (q.leftTape i).program (enable n m)
      (q.leftTape i).digits (q.denominator i) b (incrementBits t b))

noncomputable def goal : Unitary (n+scratch m p+1) :=
  exchanged (scratch m p) (q.digit i)
    (Probability.goal (j := m+1) (q.leftTape i).program (enable n m)
      (q.leftTape i).digits (q.denominator i) (bits m p))

theorem level_block :
    Block n (scratch m p) (q.level K p i) (q.goal p i) (tol (precision m p)) (levelCost K m p) :=
  (prob_block (j := m+1) K (q.leftTape i).program (enable n m)
    (q.leftTape i).digits (q.denominator i) (precision m p)).placeAt (q.digit i)

theorem level_row (ψ : State (n+scratch m p+1)) (x : Bits n) (z : Bool) :
    sample (scratch m p) (q.goal p i ψ) x z =
      (Real.cos (q.theta i x):ℂ)*sample (scratch m p) ψ x z +
      (Real.sin (q.theta i x):ℂ) *
        (if x (q.digit i) then sample (scratch m p) ψ (flip (q.digit i) x) z
          else -sample (scratch m p) ψ (flip (q.digit i) x) z) := by
  have e := prob_angle (j := m+1) (q.leftTape i).program (enable n m)
    (q.leftTape i).digits (q.denominator i) (bits m p)
  have f : physical (j := m+1) (q.leftTape i).program (enable n m)
      (q.leftTape i).digits (q.denominator i) = q.theta i := funext (q.physical_eq i)
  rw [f] at e
  have t := exchange_row _ (q.digit i) _ _ e ψ x z
  rw [theta_update] at t
  exact t

def circuit := flatten (q.level K p) (List.finRange m)
noncomputable def exactDigit := product (q.goal p) (List.finRange m)

theorem certified :
    Block n (scratch m p) (q.circuit K p) (q.exactDigit p) (tol p) (digitCost K m p) := by
  have h := collect (q.level_block K p) (List.finRange m)
  rw [List.length_finRange] at h
  exact h.relax (allowance m p) le_rfl

end Request
end Fourier.CliffordT.Digit
