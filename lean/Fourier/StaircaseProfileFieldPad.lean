import Fourier.StaircaseProfileField

/-!
# Field placement across nested clean registers

The padding used for logical pulses and the scratch convention of
the variable radix circuit are both literal extensions of the field.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Wire.Field
open CliffordT

variable {n q r Q : ℕ} (F : Field n q)

def addZeros (e : q+r = Q) : Field n Q := e ▸ F.post (blank r)

def expand (le : q ≤ Q) := F.addZeros (Nat.add_sub_of_le le)

theorem addZeros_code (e : q+r = Q) (x : Bits n) :
    (F.addZeros e).code x = append e (blank _) (F.code x) := by subst Q; rfl

theorem expand_ket (le : q ≤ Q) (x : Bits n) :
    ket ((F.expand le).code x) = padded le (blank _) (ket (F.code x)) := by
  rw [expand,padded,keep_basis,addZeros_code]

theorem addZeros_cost (e : q+r = Q) : (F.addZeros e).cost = F.cost := by
  subst Q
  simp [addZeros]

@[simp] theorem expand_cost (le : q ≤ Q) : (F.expand le).cost = F.cost :=
  F.addZeros_cost _

def scratch (k : ℕ) := (F.post (blank k)).post (blank 1)

@[simp] theorem scratch_cost (k : ℕ) : (F.scratch k).cost = F.cost := by simp [scratch]

theorem fresh (k : ℕ) (x : Bits n) :
    (F.post (blank k)).code x = Rotation.fresh k (F.code x) := by
  funext i
  change Fin.append _ _ i = _
  cases i using Fin.addCases with
  | left i => simp [Rotation.fresh]
  | right i => simp [Rotation.fresh,blank]

theorem scratch_code (k : ℕ) (x : Bits n) :
    (F.scratch k).code x = Rotation.join (Rotation.fresh k (F.code x)) (blank 1) := by
  change Fin.append ((F.post (blank k)).code x) _ = _
  rw [fresh]
  funext i
  cases i using Fin.lastCases with
  | last =>
    rw [Rotation.join_last]
    exact Fin.append_right _ _ (0 : Fin 1)
  | cast i =>
    rw [Rotation.join_old]
    exact Fin.append_left _ _ _

theorem scratch_ket (k : ℕ) (x : Bits n) :
    ket ((F.scratch k).code x) = Digit.ket k (F.code x) false := by
  rw [scratch_code,ket,EuclideanSpace.basisFun_apply]
  rfl

end Fourier.Staircase.Profile.Wire.Field
