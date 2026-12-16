import Fourier.FmmFlag

/-!
# Reversible transduction arithmetic

Starting from a Boolean lookup tape carrying the two table totals and
gap, construct the exact scaled numerator and denominator. The public
coefficient, the denominator shift and leading zero padding are just
wire selections. Three full multiplications use quadratic workspace.
-/

namespace Fourier.Fmm.Operands
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

variable {n k m w l : ℕ} (a : Plan)

def pad (z : Fin m) (v : Word w m) (h : w ≤ l) : Word l m :=
  Fin.append v (fun _ : Fin (l-w) => z) ∘ Fin.cast (Nat.add_sub_of_le h).symm

theorem pad_read (P : Program n k) (z : Fin (n+k)) (v : Word w (n+k)) (h : w ≤ l)
    (x : Bits n) (hz : P.values x z = false) : read P (pad z v h) x = read P v x := by
  rw [pad,read_cast,read_append,read_zeros _ _ _ hz,mul_zero,add_zero]

abbrev lastMass (k : ℕ) := extent k a.R a.R
abbrev lastTop (k : ℕ) := extent (lastMass a k) (a.R+a.R) (a.b+9)
abbrev lastGap (k : ℕ) := extent (lastTop a k) (a.d+1) (a.d+1)
abbrev digits := a.R+a.R+(a.b+9)
def shiftBy := a.b+9+a.B+a.B

theorem mass_ge : k ≤ lastMass a k := extent_ge _ _ _
theorem top_ge : k ≤ lastTop a k := (mass_ge _).trans (extent_ge _ _ _)
theorem gap_ge : k ≤ lastGap a k := (top_ge _).trans (extent_ge _ _ _)

theorem fits_top : digits a ≤ 2*digits a := by omega
theorem fits_gap : (a.d+1+(a.d+1))+shiftBy a ≤ 2*digits a := by
  unfold digits shiftBy Plan.R
  omega

variable (P : Program n k) (z one : Fin (n+k)) (r c : Word a.R (n+k)) (g : Word (a.d+1) (n+k))

def mass := multiply P z r a.R c

def high : Bundle n (lastTop a k) (digits a) :=
  let q := mass a P z r c
  let h := mass_ge (k := k) a
  multiply q.program (lift h z) q.digits (a.b+9)
    (lift h ∘ literal z one (a.b+9) (Public.numerator a))

theorem high_keeps : Keeps P (high a P z one r c).program :=
  (multiply_keeps P z r c).trans (multiply_keeps _ _ _ _) (mass_ge a)

theorem high_number (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true) :
    (high a P z one r c).number x = top a (read P r x) (read P c x) := by
  have keep := multiply_keeps P z r c
  let h := mass_ge (k := k) a
  let q := multiply P z r a.R c
  refine (multiply_correct q.program (lift h z) q.digits
    (lift h ∘ literal z one (a.b+9) (Public.numerator a)) x ((keep.use h x z).trans hz)).trans ?_
  exact congrArg₂ Nat.mul (multiply_correct P z r c x hz)
    ((keep.read h x _).trans (read_literal _ _ _ _ hz ho _ _ (Public.fits a)))

def square : Bundle n (lastGap a k) (a.d+1+(a.d+1)) :=
  let q := high a P z one r c
  let h := top_ge (k := k) a
  multiply q.program (lift h z) (lift h ∘ g) (a.d+1) (lift h ∘ g)

theorem square_keeps : Keeps (high a P z one r c).program (square a P z one r c g).program :=
  multiply_keeps _ _ _ _

theorem keeps : Keeps P (square a P z one r c g).program :=
  (high_keeps _ _ _ _ _ _).trans (square_keeps _ _ _ _ _ _ _) (top_ge _)

theorem square_number (x : Bits n) (hz : P.values x z = false) :
    (square a P z one r c g).number x = read P g x * read P g x := by
  have keep := high_keeps a P z one r c
  let h := top_ge (k := k) a
  refine (multiply_correct (high a P z one r c).program (lift h z) (lift h ∘ g)
    (lift h ∘ g) x ((keep.use h x z).trans hz)).trans ?_
  exact congrArg₂ Nat.mul (keep.read h x g) (keep.read h x g)

def A : Word (2*digits a) (n+lastGap a k) :=
  pad (lift (gap_ge a) z)
    (lift (show lastTop a k ≤ lastGap a k from extent_ge _ _ _) ∘ (high a P z one r c).digits)
      (fits_top a)

def B : Word (2*digits a) (n+lastGap a k) :=
  let zero := lift (gap_ge a) z
  pad zero (shift zero (shiftBy a) (square a P z one r c g).digits) (fits_gap a)

theorem A_read (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true) :
    read (square a P z one r c g).program (A a P z one r c) x =
      top a (read P r x) (read P c x) := by
  have hz' := ((keeps a P z one r c g).use (gap_ge a) x z).trans hz
  rw [A,pad_read _ _ _ _ _ hz',(square_keeps a P z one r c g).read]
  exact high_number _ _ _ _ _ _ _ hz ho

theorem B_read (x : Bits n) (hz : P.values x z = false) :
    read (square a P z one r c g).program (B a P z one r c g) x =
      bottom a (read P g x) := by
  have hz' := ((keeps a P z one r c g).use (gap_ge a) x z).trans hz
  unfold B
  dsimp only
  rw [pad_read _ _ _ _ _ hz',read_shift _ _ _ hz']
  exact congrArg (fun d => 2^shiftBy a * d) (square_number _ _ _ _ _ _ _ _ hz)

theorem size (k : ℕ) : lastGap a k ≤ k + 50*(a.R+10)^2 := by
  have hb : a.b+9 ≤ a.R+10 := by unfold Plan.R Plan.B; omega
  have hd : a.d+1 ≤ a.R+10 := by unfold Plan.R; omega
  have m := extent_le k a.R a.R
  have t := extent_le (lastMass a k) (a.R+a.R) (a.b+9)
  have g := extent_le (lastTop a k) (a.d+1) (a.d+1)
  have t' : (a.b+9)*(a.R+a.R+5*(a.R+a.R+(a.b+9))) ≤
      (a.R+10)*(a.R+a.R+5*(a.R+a.R+(a.R+10))) := by gcongr
  have g' : (a.d+1)*(a.d+1+5*(a.d+1+(a.d+1))) ≤
      (a.R+10)*(a.R+10+5*(a.R+10+(a.R+10))) := by gcongr
  unfold lastGap lastTop lastMass at *
  nlinarith

end Fourier.Fmm.Operands
