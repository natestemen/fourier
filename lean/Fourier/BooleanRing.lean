import Fourier.FmmPowerTape
import Fourier.BooleanFloor

/-!
# Integer arithmetic modulo the word size

Ring operations may overflow at any intermediate step. Their exact
residues still compose, including for signed operands and constants.
Only the input to a non-ring operation needs a width certificate.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.RingTape
open Compare Cordic
variable {n k w : ℕ}

inductive Op where
  | add | sub | mul

def Op.eval : Op → ℤ → ℤ → ℤ
  | .add => (· + ·)
  | .sub => (· - ·)
  | .mul => (· * ·)

theorem Op.congr (op : Op) {m a b c d : ℤ}
    (l : a ≡ b [ZMOD m]) (r : c ≡ d [ZMOD m]) :
    op.eval a c ≡ op.eval b d [ZMOD m] := by
  cases op with
  | add => exact l.add r
  | sub => exact l.sub r
  | mul => exact l.mul r

def Op.last (w k : ℕ) : Op → ℕ
  | .add | .sub => k+5*w
  | .mul => extent k w w

theorem Op.ge (op : Op) (w k : ℕ) : k ≤ op.last w k := by
  cases op with
  | add | sub => exact Nat.le_add_right _ _
  | mul => exact extent_ge _ _ _

theorem Op.charge (op : Op) (w k : ℕ) : op.last w k ≤ k + 11*w^2 := by
  cases op with
  | add | sub =>
    change k+5*w ≤ _
    nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) w]
  | mul =>
    exact (extent_le _ _ _).trans (by apply le_of_eq; ring)

variable (P : Program n k) (z o : Fin (n+k)) (u v : Word w (n+k))

def Op.emit : (op : Op) → Bundle n (op.last w k) w
  | .add =>
    let r := ripple false P z w u v
    ⟨r.program,r.digits⟩
  | .sub =>
    let r := ripple true P z w u v
    ⟨r.program,r.digits⟩
  | .mul =>
    let r := multiply P z u w v
    ⟨r.program,lowPart r.digits⟩

variable (op : Op)

theorem Op.keeps : Keeps P (op.emit P z u v).program := by
  cases op with
  | add => exact ripple_keeps false P z u v
  | sub => exact ripple_keeps true P z u v
  | mul => exact multiply_keeps _ _ _ _

theorem Op.modular (x : Bits n) (hz : P.values x z = false) :
    ((op.emit P z u v).number x:ℤ) ≡
      op.eval (read P u x) (read P v x) [ZMOD 2^w] := by
  cases op with
  | add =>
    have h := ripple_mod P z u v x
    simp only [hz,Bool.toNat_false,add_zero] at h
    have q := Int.natCast_modEq_iff.mpr h
    push_cast at q
    exact q
  | sub => exact sub_mod P x z hz u v
  | mul =>
    let r := multiply P z u w v
    have he : read r.program r.digits x = _ := multiply_correct P z u v x hz
    refine (cut_mod r.program x r.digits).trans ?_
    rw [he,Nat.cast_mul]
    exact Int.ModEq.refl _

def constant (z o : Fin (n+k)) (w : ℕ) (v : ℤ) :=
  literal z o w (v % 2^w).toNat

theorem constant_mod (w : ℕ) (t : ℤ) (x : Bits n) (hz : P.values x z = false)
    (ho : P.values x o = true) :
    (read P (constant (n := n) (k := k) z o w t) x:ℤ) ≡ t [ZMOD 2^w] := by
  have ne := Int.emod_nonneg t (show (2:ℤ)^w ≠ 0 by positivity)
  have lt : (t % 2^w).toNat < 2^w := by
    rw [←Int.ofNat_lt,Int.toNat_of_nonneg ne,Nat.cast_pow,Nat.cast_ofNat]
    exact Int.emod_lt_of_pos t (by positivity)
  rw [constant,read_literal _ _ _ _ hz ho _ _ lt,Int.toNat_of_nonneg ne]
  unfold Int.ModEq
  rw [Int.emod_emod]

end Fourier.CliffordT.Boolean.Arithmetic.RingTape
