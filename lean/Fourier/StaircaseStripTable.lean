import Fourier.StaircaseStripMass
import Fourier.FmmSquareFilters
import Fourier.FmmInstalled
import Fourier.FmmTreeCalibration

/-!
# Reusing the physical star mass compiler for a strip

The existing fixed-point generator accepts a star instance. Add a row
at zero, translate all real coordinates by a grid length, and multiply
each computed row weight by its new coordinate. This recovers the
square residue to the same relative accuracy. The artificial row has
multiplier zero and cannot be sampled. One extra slot and one extra
coordinate bit suffice.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open FiniteExterior Fmm ExteriorAngles CliffordT

def plan (a : Plan) := Fmm.Square.starPlan a a.r

variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I]
    (S : Fmm.Square a I) (spare : Fintype.card I < a.K)

def enlarged : Strict (plan a) (Option I) I := S.enlarge spare a.r

def amount (i : I) := (enlarged S spare).rowWord (some i) * S.raisedX (some i)

theorem relative (i : I) :
    Rel ((plan a).u/16) (S.a i ^ 2) (decode (plan a) (amount S spare i)) := by
  have pos : 0 < (S.raisedX (some i) : ℝ) := Nat.cast_pos.mpr (S.raisedX_pos i)
  have h := ((enlarged S spare).rowWord_spec (some i)).scale pos.le
  have e : (enlarged S spare).a (some i) ^ 2 * (S.raisedX (some i) : ℝ) = S.a i ^ 2 := by
    change (S.a i / Real.sqrt (S.raisedX (some i) : ℝ))^2 * _ = _
    rw [div_pow,Real.sq_sqrt pos.le,div_mul_cancel₀ _ pos.ne']
  rw [e] at h
  convert h using 1
  rw [amount,decode,decode,Nat.cast_mul,mul_div_right_comm]

theorem amount_lt (i : I) : amount S spare i < 2^((plan a).B+2*(plan a).d+1) :=
  mass_cap (relative S spare i) ((S.row_range i).2.trans
    (pow_le_pow_right₀ (by norm_num) (show 2*a.d ≤ 2*(plan a).d by
      change 2*a.d ≤ 2*(a.d+1); omega)))

def address : I ↪ Bits (plan a).d where
  toFun i := Digit.binary (plan a).d (S.raisedX (some i))
  inj' := by
    intro i j e
    have eq := congrArg Boolean.Compare.value e
    erw [Digit.binary_value _ _ (S.raisedX_lt (some i)),Digit.binary_value _ _ (S.raisedX_lt (some j))] at eq
    exact S.x_inj (Nat.add_right_cancel eq)

variable {n : ℕ} (wire : Fin (plan a).d ↪ Fin n)

def tree : Tree n (plan a).d I where
  wire := wire
  label := address S
  weight _ := S.a
  nonneg _ i := (S.a_pos i).le
  independent _ _ _ := rfl

def table : Tree.Table (plan a) (tree S wire) where
  value _ := amount S spare
  relative _ i := relative S spare i
  width _ i := amount_lt S spare i
  capacity := S.cap

namespace Lines
variable {r k : ℕ} {B : Lines r} (ok : B.Fits a) {z : Fin (k+1) → ℕ} (e : B.Lists z)

include e in
theorem normalization (x : Bits n) :
    Fmm.Packet.mass ((tree (B.square a ok) wire).weight x) = (k:ℝ)+1 :=
  e.total_sq ok

include e in
theorem no_miss (x : Bits n) :
    Fmm.Packet.miss ((tree (B.square a ok) wire).weight x) = 0 := by
  rw [Fmm.Packet.miss,normalization wire ok e,if_neg (by positivity)]

theorem entry (o : ℕ) (x : Bits n) (i : B.Active) :
    Fmm.Packet.sample ((tree (B.square a ok) wire).weight x) i =
      Real.sqrt (mass (labels o z) (e.rank i)) / Real.sqrt ((k:ℝ)+1) := by
  rw [Fmm.Packet.sample,normalization wire ok e,e.mass_eq ok,
    Real.sqrt_sq ((B.square a ok).a_pos i).le]
  simp [tree]

end Lines
end Fourier.Staircase.Peel
