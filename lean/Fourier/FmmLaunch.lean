import Fourier.FmmPacket

/-!
# Whole launch isometries including all raw source labels

The private registers U and V represent arbitrary unused binary strings.
They are retained with failure bits even on descriptor superpositions.
All columns, including failures, are part of the two reflection spaces.
-/

noncomputable section
namespace Fourier.Fmm
open Real Finset FiniteExterior
open scoped Matrix

/-- The left and right invalid sectors are private to the two launches. -/
abbrev Raw (X Y U V : Type*) := Signal X Y ⊕ U ⊕ V

namespace Geometry
variable {p : Plan} {X Y U V : Type*} [Fintype X] [Fintype Y]
  [DecidableEq X] [DecidableEq Y] [DecidableEq U] [DecidableEq V]
  (G : Geometry p.d X Y)

def leftRaw (l : Fin p.J) : X ⊕ U → Raw X Y U V → ℝ
  | .inl i, .inl w => G.left l i w
  | .inr u, .inr (.inl v) => if u = v then 1 else 0
  | _, _ => 0

def rightRaw (l : Fin p.J) : Y ⊕ V → Raw X Y U V → ℝ
  | .inl j, .inl w => G.right l j w
  | .inr v, .inr (.inr u) => if v = u then 1 else 0
  | _, _ => 0

variable [Fintype U] [Fintype V]

omit [DecidableEq V] [DecidableEq Y] in
theorem leftRaw_dot (l : Fin p.J) (i k : X ⊕ U) :
    ∑ w : Raw X Y U V, G.leftRaw l i w * G.leftRaw l k w = if i = k then 1 else 0 := by
  cases i <;> cases k
  · rw [Fintype.sum_sum_type]
    simp only [leftRaw,left_dot,mul_zero,sum_const_zero,add_zero,Sum.inl.injEq]
  all_goals simp [Fintype.sum_sum_type,leftRaw,eq_comm]

omit [DecidableEq U] [DecidableEq X] in
theorem rightRaw_dot (orth : G.matrixᴴ * G.matrix = 1) (l : Fin p.J) (i k : Y ⊕ V) :
    ∑ w : Raw X Y U V, G.rightRaw l i w * G.rightRaw l k w = if i = k then 1 else 0 := by
  cases i <;> cases k <;> simp [Fintype.sum_sum_type,rightRaw,G.right_dot orth,eq_comm]

theorem left_right (l : Fin p.J) (i : X) (j : Y) :
    ∑ w : Raw X Y U V, G.leftRaw l (.inl i) w * G.rightRaw l (.inl j) w =
      if G.location i j = l then scale p * G.coeff i j else 0 := by
  rw [Fintype.sum_sum_type]
  simp only [leftRaw,rightRaw,mul_zero,sum_const_zero,add_zero,packet_overlap]

end Geometry

section Uniform
variable {A B Z : Type*} [Fintype Z] {p : Plan}

def uniform (p : Plan) (f : Fin p.J → A → Z → ℝ) : Matrix (Fin p.J × Z) A ℂ :=
  Matrix.of fun h i => ((f h.1 i h.2 / √(p.J:ℝ) : ℝ) : ℂ)

theorem uniform_mul (f : Fin p.J → A → Z → ℝ) (g : Fin p.J → B → Z → ℝ)
    (i : A) (j : B) :
    ((uniform p f)ᴴ * uniform p g) i j =
      (((∑ l, ∑ w, f l i w * g l j w) / (p.J:ℝ) : ℝ) : ℂ) := by
  rw [Matrix.mul_apply,Fintype.sum_prod_type]
  simp only [Matrix.conjTranspose_apply,uniform,Matrix.of_apply,Complex.star_def,
    Complex.conj_ofReal,←Complex.ofReal_mul,←Complex.ofReal_sum,div_mul_div_comm,
    ←sq,sq_sqrt (J_pos p).le,←sum_div]

theorem uniform_iso [DecidableEq A] (f : Fin p.J → A → Z → ℝ)
    (h : ∀ l i j, ∑ w, f l i w * f l j w = if i = j then (1:ℝ) else 0) :
    (uniform p f)ᴴ * uniform p f = 1 := by
  ext i j
  rw [uniform_mul,Matrix.one_apply]
  by_cases e : i = j
  · simp [h,e,div_self (J_pos p).ne']
  · simp [h,e]

end Uniform

namespace Geometry
variable {p : Plan} {X Y : Type*} (G : Geometry p.d X Y)
  (U V : Type*) [DecidableEq X] [DecidableEq Y] [DecidableEq U] [DecidableEq V]
  [Fintype X] [Fintype Y] [Fintype U] [Fintype V]

def L : Matrix (Fin p.J × Raw X Y U V) (X ⊕ U) ℂ := uniform p G.leftRaw
def R : Matrix (Fin p.J × Raw X Y U V) (Y ⊕ V) ℂ := uniform p G.rightRaw

omit [DecidableEq V] [DecidableEq Y] in
theorem L_iso : (G.L U V)ᴴ * G.L U V = 1 := uniform_iso _ G.leftRaw_dot

omit [DecidableEq U] [DecidableEq X] in
theorem R_iso (orth : G.matrixᴴ * G.matrix = 1) : (G.R U V)ᴴ * G.R U V = 1 :=
  uniform_iso _ (G.rightRaw_dot orth)

theorem cross : (G.L U V)ᴴ * G.R U V =
    (sin (angle p) : ℂ) • Matrix.fromBlocks G.matrix 0 0 0 := by
  ext i j
  rw [L,R,uniform_mul,Matrix.smul_apply]
  cases i <;> cases j
  · simp only [left_right,sum_ite_eq,mem_univ,if_true,Matrix.fromBlocks_apply₁₁,matrix,
      Matrix.of_apply,smul_eq_mul,←Complex.ofReal_mul]
    unfold scale
    have := J_pos p
    congr 1
    field_simp
  all_goals simp [Fintype.sum_sum_type,leftRaw,rightRaw]

end Geometry
end Fourier.Fmm
