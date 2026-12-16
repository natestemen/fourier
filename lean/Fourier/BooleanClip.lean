import Fourier.FmmWireParts
import Fourier.BooleanSignExtend

/-!
# Saturating signed-to-unsigned output with a live-bit mask

Clipping negative values and suppressing padding precede copying to
the narrower table field. There is no assumption on the value at an
inactive position.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Signed
open Compare

variable {n k w r : ℕ} (P : Program n k) (z act : Fin (n+k))
  (a : Word (w+1) (n+k)) (hr : r ≤ w+1)

def clip : Bundle n (k+3*r+r) r :=
  let y := selectWord P (a (Fin.last w)) r (fun _ => z) (lowPart (chopped a hr))
  mask y.program (lift (Nat.le_add_right _ _) act) r y.digits

theorem clip_keeps : Keeps P (clip P z act a hr).program :=
  (select_keeps P (a (Fin.last w)) (fun _ => z) (lowPart (chopped a hr))).trans
    (mask_keeps _ _ _) (Nat.le_add_right _ _)

theorem clip_value (x : Bits n) (hz : P.values x z = false) :
    (clip P z act a hr).number x = ((get P a x).toNat % 2^r)*(P.values x act).toNat := by
  let y := selectWord P (a (Fin.last w)) r (fun _ => z) (lowPart (chopped a hr))
  have keep : Keeps P y.program := select_keeps _ _ _ _
  have he : read y.program y.digits x = (get P a x).toNat % 2^r := by
    refine (select_read P (a (Fin.last w)) (fun _ => z) (lowPart (chopped a hr)) x).trans ?_
    rw [read_zeros _ _ _ hz,chopped_low]
    have s : P.values x (a (Fin.last w)) = true ↔ get P a x < 0 := sign (P.values x ∘ a)
    by_cases h : P.values x (a (Fin.last w)) = true
    · rw [if_pos h,Int.toNat_of_nonpos (s.mp h).le,Nat.zero_mod]
    · have e : get P a x = (read P a x:ℤ)-2^(w+1)*(P.values x (a (Fin.last w))).toNat := code _
      simp [h,e]
  refine (mask_correct y.program (lift (Nat.le_add_right _ _) act) y.digits x).trans ?_
  rw [he,keep.use]

end Fourier.CliffordT.Boolean.Arithmetic.Signed
