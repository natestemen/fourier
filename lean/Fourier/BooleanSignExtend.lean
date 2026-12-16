import Fourier.BooleanSigned

/-!
# Exact sign extension by aliasing the top wire

Expanding one signed output to the larger modular word of the next
stage costs no Boolean instructions. Every replicated bit is a reference
to an existing wire.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Signed
open Compare
variable {n k w l m : ℕ}

def extend (a : Word (w+1) m) (h : w+1 ≤ l) : Word l m :=
  Fin.append a (fun _ : Fin (l-(w+1)) => a (Fin.last w)) ∘
    Fin.cast (Nat.add_sub_of_le h).symm

private theorem repeated (c : Bool) (m : ℕ) :
    value (fun _ : Fin m => c) + c.toNat = 2^m*c.toNat := by
  induction m with
  | zero => simp [value]
  | succ m ih =>
    rw [value_last,pow_succ,mul_assoc,Function.comp_def]
    linarith only [ih]

theorem extend_eq (P : Program n k) (x : Bits n) (a : Word (w+1) (n+k)) (h : w+1 ≤ l) :
    (read P (extend a h) x:ℤ) = get P a x + 2^l*(P.values x (a (Fin.last w))).toNat := by
  let c := P.values x (a (Fin.last w))
  let q := l-(w+1)
  have eq : (read P (fun _ : Fin q => a (Fin.last w)) x:ℤ) + c.toNat = (2:ℤ)^q*c.toNat := by
    have t : read P (fun _ : Fin q => a (Fin.last w)) x + c.toNat = 2^q*c.toNat := repeated _ _
    exact_mod_cast t
  have p : (2:ℤ)^l = 2^(w+1) * (2:ℤ)^q := by rw [←pow_add,Nat.add_sub_of_le h]
  have he : get P a x = (read P a x:ℤ)-2^(w+1)*c.toNat := code _
  rw [extend,read_cast,read_append,he,Nat.cast_add,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,p]
  change (read P a x:ℤ) + 2^(w+1)*(read P (fun _ : Fin q => a (Fin.last w)) x:ℤ) =
    (read P a x:ℤ) - (2:ℤ)^(w+1)*c.toNat + 2^(w+1)*2^q*c.toNat
  linear_combination (2:ℤ)^(w+1)*eq

theorem extend_mod (P : Program n k) (x : Bits n) (a : Word (w+1) (n+k)) (h : w+1 ≤ l) :
    (read P (extend a h) x:ℤ) ≡ get P a x [ZMOD 2^l] := by
  rw [extend_eq,Int.modEq_iff_dvd]
  exact ⟨-(P.values x (a (Fin.last w))).toNat,by ring⟩

end Fourier.CliffordT.Boolean.Arithmetic.Signed
