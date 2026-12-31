import Fourier.StaircaseCauchySignal

/-!
# Columns with uniform descriptor weight

The same scalar multiplies every descriptor associated with a fixed
input. These expansions are in the computational basis of a whole
physical lane. In particular private failures retain the descriptor.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm
open Fmm.Square.Pulse (atLabel isometry)
variable {a : Plan} {I W : Type} [Fintype I] [Fintype W] {n : ℕ}

def coefficient (a : Plan) (z : Exterior.Space I) (p : Fin a.J × I) : ℂ :=
  z p.2 / (Real.sqrt (a.J:ℝ) : ℂ)

theorem expand_at (v : W → Bits n) (z : Exterior.Space W) :
    (atLabel v).toEuclideanLin z = ∑ w, z w • ket (v w) := by
  ext x
  simp only [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,atLabel,
    Matrix.of_apply,WithLp.ofLp_sum,Finset.sum_apply,PiLp.smul_apply,smul_eq_mul,ket,
    EuclideanSpace.basisFun_apply,PiLp.single_apply]
  apply Finset.sum_congr rfl
  intro w _
  simp [mul_ite,ite_mul]

theorem expand_uniform (out : Seeds a W n) (f : Fin a.J → I → W → ℝ) (z : Exterior.Space I) :
    (atLabel out * Fmm.uniform a f).toEuclideanLin z =
      ∑ p : Fin a.J × I, coefficient a z p •
        ∑ y, (f p.1 p.2 y:ℂ) • ket (out (p.1,y)) := by
  erw [apply_mul,expand_at out ((Fmm.uniform a f).toEuclideanLin z),Fintype.sum_prod_type,Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro l _
  simp only [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,Fmm.uniform,
    Matrix.of_apply,Finset.sum_smul,Finset.smul_sum,smul_smul,coefficient,Complex.ofReal_div]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro y _
  congr 1
  ring

variable [DecidableEq I] (b : Seeds a I n)

def fan : Matrix (Bits n) I ℂ := atLabel b *
    Fmm.uniform a (fun _ i j => if j = i then 1 else 0)

theorem fan_iso (inj : Function.Injective b) : (fan b)ᴴ * fan b = 1 := by
  apply Particle.product_iso (isometry b inj)
  apply Fmm.uniform_iso
  intro l i j
  simp [eq_comm]

theorem fan_state (z : Exterior.Space I) :
    (fan b).toEuclideanLin z = initialState b (coefficient a z) := by
  erw [fan,expand_uniform b (fun _ i j => if j = i then 1 else 0) z]
  simp [initialState,ite_smul]

theorem fan_basis (i : I) :
    (fan b).toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) =
      ∑ l : Fin a.J, (1/(Real.sqrt (a.J:ℝ) : ℂ)) • ket (b (l,i)) := by
  rw [fan_state,initialState,Fintype.sum_prod_type]
  simp [coefficient,EuclideanSpace.basisFun_apply,PiLp.single_apply,ite_div,ite_smul]

end Fourier.Staircase.Cauchy
