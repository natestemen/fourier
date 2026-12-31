import Fourier.StaircaseFourierIndexDigits

/-!
# Deriving the joint group encoding from the blank data words

Different files may require different group sizes. The unchanged
bits outside the factorial digits recover the whole original record,
and the digits then recover the permutation uniquely.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}
namespace Family
variable {F : Family ι u} {n d : ℕ}

def trailer (d : ℕ) : Bits n ↪ Bits (n+d+1) where
  toFun x := Rotation.join (Rotation.fresh d x) (fun _ => false)
  inj' := by
    intro x y h
    have e : Rotation.fresh d x = Rotation.fresh d y := by
      funext i
      simpa only [Rotation.join_old] using congrFun h i.castSucc
    simpa using congrArg (Rotation.data (n := n) (k := d)) e

structure Blank (F : Family ι u) (n d : ℕ) where
  bank : Digit.Bank n d u
  data : F.Raw ↪ Bits n
  zero : ∀ i, bank.Zero (data i)
  size : ∀ i, bank.size (data i) = F.size i.1

namespace Blank
variable (A : Blank F n d)

def groupWord (i : F.Raw) (g : GroupN (F.size i.1)) :=
  A.bank.encodeAt (A.data i) (A.size i) g

omit [Fintype ι] in
theorem outside (i : F.Raw) (g : GroupN (F.size i.1)) :
    A.bank.Outside (A.groupWord i g) (A.data i) :=
  A.bank.outside_encode _ _

omit [Fintype ι] in
theorem key {i j : F.Raw} {g : GroupN (F.size i.1)} {h : GroupN (F.size j.1)}
    (e : A.groupWord i g = A.groupWord j h) : i = j := by
  apply A.data.injective
  funext l
  by_cases t : ∃ z, A.bank.slots z = l
  · obtain ⟨z,rfl⟩ := t
    rw [A.zero,A.zero]
  exact ((A.outside i g l t).symm.trans (congrFun e l)).trans (A.outside j h l t)

omit [Fintype ι] in
theorem perm (i : F.Raw) : Function.Injective (A.groupWord i) := by
  have aux (x : Bits n) (j : ℕ) (h : A.bank.size x = j) :
      Function.Injective (A.bank.encodeAt x h) := by
    subst j
    exact A.bank.encode_injective x
  exact aux _ _ (A.size i)

def encoded : F.Groups ↪ Bits n where
  toFun z := A.groupWord ⟨z.1,z.2.1,z.2.2.1⟩ z.2.2.2
  inj' := by
    rintro ⟨i,a,z,g⟩ ⟨j,b,v,h⟩ e
    have ij := A.key (i := ⟨i,a,z⟩) (j := ⟨j,b,v⟩) (g := g) (h := h) e
    have ij' : i = j := congrArg Sigma.fst ij
    subst j
    have h' : (a,z) = (b,v) := eq_of_heq (Sigma.mk.inj ij).2
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj h'
    have eq : g = h := A.perm ⟨i,a,z⟩ e
    subst h
    rfl

theorem trailer_ket (x : Bits n) (j : ℕ) :
    Routing.ket (trailer j x) = Digit.ket j x false := by
  ext i
  simp [Routing.ket,Digit.ket,EuclideanSpace.basisFun_apply,trailer]

def digits (m p : ℕ) : Digits F m p n d where
  bank := A.bank
  seed := A.data
  zero := A.zero
  size := A.size
  base := A.data.trans (trailer _)
  groups := A.encoded.trans (trailer _)
  base_at i := trailer_ket (A.data i) _
  group_at i g := trailer_ket (A.groupWord i g) _

end Blank

def digitRate (K : Synthesis.Routine) := (1011000+K.slotCoefficient)*17^6

theorem digit_bill (K : Synthesis.Routine) (hu : u ≤ m) (hd : d ≤ sizeBits m) (p : ℕ) :
    Digits.bill K d u m p ≤ digitRate K * u * (sizeBits m+p)^6 := by
  have h := localBits_le (n := m) (p := p) (j := 4) (r := slots m) le_rfl
  have l : Layout.ceilLog u ≤ sizeBits m := Layout.ceilLog_le_iff.mpr
    ((hu.trans (Nat.le_succ _)).trans ((Layout.ceilLog_cover (m+1)).trans
      (Nat.pow_le_pow_right (by decide) (by unfold sizeBits; omega))))
  have h0 : 1 ≤ sizeBits m := by unfold sizeBits; omega
  have v : d+Digit.precision u (accuracy m p)+1 ≤ 17*(sizeBits m+p) := by
    unfold Digit.precision accuracy
    omega
  unfold Digits.bill Digit.Bank.bill digitRate
  apply (Nat.mul_le_mul_left u
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left v 6))).trans_eq
  ring

end Family
end Fourier.Staircase.Transform.Index
