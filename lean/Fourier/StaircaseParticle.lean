import Fourier.FmmSquareParallel
import Fourier.FmmCircuit

/-!
# The one-particle walk as a product of full-register matrices

The source tests use only the occupied label columns. The other columns
of each launch can be arbitrary provided the full matrix is unitary.
Keeping that matrix explicit lets us tensor each layer before composing
it with the next one, even when two directions share physical scratch.
-/

noncomputable section
open scoped Matrix InnerProduct
namespace Fourier.Staircase.Particle
open FiniteExterior Amplification ContinuousLinearMap
open Fmm.Square.Pulse (mark mark_iso)

variable {Ω X Y : Type} [Fintype Ω] [Fintype X] [Fintype Y]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq Y]

abbrev Op (Ω : Type) := Matrix Ω Ω ℂ

omit [DecidableEq Ω] [Fintype Y] in
theorem product_iso {A : Matrix Ω X ℂ} {B : Matrix X Y ℂ}
    (ha : Aᴴ * A = 1) (hb : Bᴴ * B = 1) : (A*B)ᴴ * (A*B) = 1 := by
  rw [Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc Aᴴ,ha,Matrix.one_mul,hb]

theorem inverse_iso {A : Op Ω} (ha : Aᴴ * A = 1) : (Aᴴ)ᴴ * Aᴴ = 1 := by
  rw [Matrix.conjTranspose_conjTranspose]
  exact mul_eq_one_comm.mp ha

def mirror (U : Op Ω) (P : Op Ω) := U * (P * Uᴴ)

omit [DecidableEq Y] in
theorem mirror_mark {U : Op Ω} (hu : Uᴴ * U = 1) (E : Matrix Ω Y ℂ) :
    mirror U (mark E) = mark (U*E) := by
  have h : U * Uᴴ = 1 := mul_eq_one_comm.mp hu
  simp only [mirror,mark,Matrix.conjTranspose_mul,Matrix.sub_mul,Matrix.add_mul,
    Matrix.one_mul,Matrix.mul_sub,Matrix.mul_add,Matrix.mul_assoc,h]

omit [DecidableEq X] in
theorem mirror_neg {U : Op Ω} (hu : Uᴴ * U = 1) (E : Matrix Ω X ℂ) :
    mirror U (-mark E) = -mark (U*E) := by
  rw [← mirror_mark hu,mirror,mirror,Matrix.neg_mul,Matrix.mul_neg]

private theorem mark_apply (D : Matrix Ω X ℂ) (hd : Dᴴ * D = 1) (x : Fmm.Space Ω) :
    (mark D).toEuclideanLin x = Amplification.refl (Fmm.iso D hd) x := by
  have pr : (D * Dᴴ).toEuclideanLin x = proj (Fmm.iso D hd) x := by
    rw [Exterior.apply_mul,Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
    change D.toEuclideanLin ((LinearMap.adjoint D.toEuclideanLin) x) =
      D.toEuclideanLin (((D.toEuclideanLin.toContinuousLinearMap)†) x)
    rw [← LinearMap.adjoint_toContinuousLinearMap]
    rfl
  rw [mark,map_sub,map_add,LinearMap.sub_apply,LinearMap.add_apply,pr]
  simp [Amplification.refl,Matrix.toEuclideanLin]

variable (R L : Op Ω) (E : Matrix Ω Y ℂ) (F : Matrix Ω X ℂ)

def cycle : Op Ω := mirror R (mark E) * mirror L (-mark F)

def layers : ℕ → Op Ω
  | 0 => R
  | i+1 => cycle R L E F * layers i

def finalMatrix (r : ℕ) := Lᴴ * layers R L E F r

variable {R L E F}
    (hr : Rᴴ * R = 1) (hl : Lᴴ * L = 1) (he : Eᴴ * E = 1) (hf : Fᴴ * F = 1)

include hr hl he hf in
theorem cycle_iso : (cycle R L E F)ᴴ * cycle R L E F = 1 := by
  rw [cycle,mirror_mark hr,mirror_neg hl]
  apply product_iso (mark_iso _ (product_iso hr he))
  rw [Matrix.conjTranspose_neg,Matrix.neg_mul,Matrix.mul_neg,mark_iso _ (product_iso hl hf)]
  abel

include hr hl he hf in
theorem layers_iso (r : ℕ) : (layers R L E F r)ᴴ * layers R L E F r = 1 := by
  induction r with
  | zero => exact hr
  | succ r ih => exact product_iso (cycle_iso hr hl he hf) ih

include hr hl he hf in
theorem layers_walk (r : ℕ) (x : Fmm.Space Y) :
    (layers R L E F r * E).toEuclideanLin x =
      walk (Fmm.iso _ (product_iso hr he)) (Fmm.iso _ (product_iso hl hf)) x r := by
  induction r with
  | zero => rfl
  | succ r ih =>
    rw [layers,Matrix.mul_assoc,Exterior.apply_mul,ih,cycle,mirror_mark hr,mirror_neg hl,
      Exterior.apply_mul,map_neg,LinearMap.neg_apply,map_neg,mark_apply _ (product_iso hr he),
      mark_apply _ (product_iso hl hf),walk]

include hr hl he hf in
theorem transfer (p : Plan) {A : Matrix X Y ℂ} (ha : Aᴴ * A = 1)
    (cross : (L*F)ᴴ * (R*E) = (Real.sin (Fmm.angle p) : ℂ) • A) :
    finalMatrix R L E F p.rounds * E = F * A := by
  have hc := congrArg Matrix.conjTranspose cross
  rw [Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose,
    Matrix.conjTranspose_smul,Complex.star_def,Complex.conj_ofReal] at hc
  have done : layers R L E F p.rounds * E = (L * F) * A := by
    apply Matrix.toEuclideanLin.injective
    apply LinearMap.ext
    intro x
    rw [layers_walk hr hl he hf,Exterior.apply_mul]
    apply walk_exact _ _ x (A.toEuclideanLin x) (Fmm.angle p)
    · exact Fmm.project _ _ _ _ _ _ cross x
    · rw [Fmm.project _ _ _ _ _ _ hc,Fmm.compose,ha]
      simp [Matrix.toEuclideanLin]
    · unfold Fmm.angle
      field_simp
      ring
    · apply ne_of_gt
      apply Real.cos_pos_of_mem_Ioo
      rw [Fmm.angle_eq]
      have := Fmm.J_pos p
      exact ⟨lt_trans (neg_lt_zero.mpr (by positivity)) (by positivity),
        div_lt_div_of_pos_left Real.pi_pos (by norm_num) (by linarith)⟩
  rw [finalMatrix,Matrix.mul_assoc,done,← Matrix.mul_assoc,← Matrix.mul_assoc,hl,Matrix.one_mul]

end Fourier.Staircase.Particle
