import Fourier.BatchWord
import Fourier.FmmSquareFilters
import Mathlib.Data.Matrix.ColumnRowPartitioned

/-!
# Amplification with bypassed exterior padding

Only the old live modes are amplified. The other modes include
occupied exterior dummy letters, so the two phase masks have to
agree on those letters. The result is the positive square transform
and the identity on every dummy, without a sector-dependent sign.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square.Pulse
open Exterior.Padding

variable {Ω I D : Type} [Fintype Ω] [DecidableEq Ω] [Fintype I] [DecidableEq I]
    [Fintype D] [DecidableEq D]

def mark (E : Matrix Ω I ℂ) := E * Eᴴ + E * Eᴴ - 1

theorem mark_iso (E : Matrix Ω I ℂ) (he : Eᴴ * E = 1) : (mark E)ᴴ * mark E = 1 := by
  have p : E * Eᴴ * (E * Eᴴ) = E * Eᴴ := by
    rw [Matrix.mul_assoc,← Matrix.mul_assoc Eᴴ,he,Matrix.one_mul]
  simp only [mark,Matrix.conjTranspose_sub,Matrix.conjTranspose_add,Matrix.conjTranspose_one,
    Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose,Matrix.sub_mul,Matrix.mul_sub,
    Matrix.mul_add,Matrix.add_mul,Matrix.one_mul,Matrix.mul_one,p]
  abel

def phase (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ) := -(mark E) - (L * Lᴴ + L * Lᴴ)

omit [Fintype Ω] [DecidableEq D] [DecidableEq I] in
theorem phase_eq (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ) :
    phase E L = -mark (Matrix.fromCols L E) := by
  rw [phase,mark,mark,Matrix.conjTranspose_fromCols_eq_fromRows_conjTranspose,
    Matrix.fromCols_mul_fromRows]
  abel

theorem phase_iso (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ)
    (he : Eᴴ * E = 1) (hl : Lᴴ * L = 1) (hx : Lᴴ * E = 0) :
    (phase E L)ᴴ * phase E L = 1 := by
  have hy : Eᴴ * L = 0 := by simpa using congrArg Matrix.conjTranspose hx
  rw [phase_eq,Matrix.conjTranspose_neg,Matrix.neg_mul,Matrix.mul_neg]
  trans (mark (Matrix.fromCols L E))ᴴ * mark (Matrix.fromCols L E)
  · abel
  apply mark_iso
  rw [Matrix.conjTranspose_fromCols_eq_fromRows_conjTranspose,Matrix.fromRows_mul_fromCols,
    hl,hx,hy,he,Matrix.fromBlocks_one]

def amplify (B : Matrix Ω Ω ℂ) (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ) :=
  B * (phase E L * (Bᴴ * (mark E * B)))

omit [DecidableEq D] in
theorem live (B : Matrix Ω Ω ℂ) (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ) (M : Matrix I I ℂ)
    (hb : Bᴴ * B = 1) (he : Eᴴ * E = 1) (hx : Lᴴ * E = 0) (hlive : B * L = L)
    (hm : Mᴴ * M = 1) (half : Eᴴ * B * E + Eᴴ * B * E = M) :
    amplify B E L * E = E * M := by
  have bo := mul_eq_one_comm.mp hb
  have lc : Lᴴ * Bᴴ = Lᴴ := by simpa using congrArg Matrix.conjTranspose hlive
  have adj : Eᴴ * Bᴴ * E + Eᴴ * Bᴴ * E = Mᴴ := by
    simpa only [Matrix.conjTranspose_mul,Matrix.conjTranspose_add,
      Matrix.conjTranspose_conjTranspose,Matrix.mul_assoc] using
        congrArg Matrix.conjTranspose half
  have first : mark E * (B * E) = E * M - B * E := by
    rw [mark,Matrix.sub_mul,Matrix.one_mul,Matrix.add_mul,Matrix.mul_assoc,← Matrix.mul_assoc Eᴴ,
      ← Matrix.mul_add,half]
  have second : Bᴴ * (mark E * (B * E)) = Bᴴ * E * M - E := by
    rw [first,Matrix.mul_sub,← Matrix.mul_assoc,← Matrix.mul_assoc,hb,Matrix.one_mul]
  have third : phase E L * (Bᴴ * E * M - E) = Bᴴ * E * M := by
    have q : Lᴴ * (Bᴴ * E * M - E) = 0 := by
      rw [Matrix.mul_sub,← Matrix.mul_assoc,← Matrix.mul_assoc,lc,hx,Matrix.zero_mul,sub_zero]
    have w : Eᴴ * (Bᴴ * E * M - E) + Eᴴ * (Bᴴ * E * M - E) = -1 := by
      rw [Matrix.mul_sub,← Matrix.mul_assoc,← Matrix.mul_assoc,he,sub_add_sub_comm,
        ← Matrix.add_mul,adj,hm]
      abel
    rw [phase,mark,Matrix.sub_mul,Matrix.neg_mul,Matrix.sub_mul,Matrix.one_mul,
      Matrix.add_mul,Matrix.add_mul,Matrix.mul_assoc,Matrix.mul_assoc L,← Matrix.mul_add,
      w,q,Matrix.mul_zero,Matrix.mul_neg,Matrix.mul_one]
    abel
  rw [amplify,Matrix.mul_assoc,Matrix.mul_assoc,Matrix.mul_assoc,Matrix.mul_assoc,
    second,third,← Matrix.mul_assoc,← Matrix.mul_assoc,bo,Matrix.one_mul]

omit [DecidableEq I] in
theorem bypass (B : Matrix Ω Ω ℂ) (E : Matrix Ω I ℂ) (L : Matrix Ω D ℂ)
    (hb : Bᴴ * B = 1) (hl : Lᴴ * L = 1) (hx : Lᴴ * E = 0) (hlive : B * L = L) :
    amplify B E L * L = L := by
  have hy : Eᴴ * L = 0 := by simpa using congrArg Matrix.conjTranspose hx
  have back : Bᴴ * L = L := by
    calc
      _ = Bᴴ * (B * L) := by rw [hlive]
      _ = L := by rw [← Matrix.mul_assoc,hb,Matrix.one_mul]
  have m : mark E * L = -L := by
    rw [mark,Matrix.sub_mul,Matrix.add_mul,Matrix.one_mul,Matrix.mul_assoc,hy,
      Matrix.mul_zero,add_zero,zero_sub]
  have p : phase E L * L = -L := by
    rw [phase,Matrix.sub_mul,Matrix.neg_mul,m,Matrix.add_mul,Matrix.mul_assoc,hl,Matrix.mul_one]
    abel
  rw [amplify,Matrix.mul_assoc,Matrix.mul_assoc,Matrix.mul_assoc,Matrix.mul_assoc,
    hlive,m,Matrix.mul_neg,back,Matrix.mul_neg,p]
  exact (congrArg (fun X => B * X) (show - -L = L by abel)).trans hlive

end Fourier.Fmm.Square.Pulse
