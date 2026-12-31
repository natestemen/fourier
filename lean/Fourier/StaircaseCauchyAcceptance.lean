import Fourier.StaircaseCauchyFlag
import Fourier.StaircaseCauchyCoin

/-!
# A geometric comparison for the signed flag layer

On matched pairs we substitute the exact acceptance angle. On all other
words the comparison keeps the rounded angle. This replacement is made
inside the proof, while the gate list still uses the dictionary bits.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect
open Particle (sign)
variable {a : Plan} {n h g : ℕ} {X Y : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)
    (s : Fmm.Offer.Selection n a.d g) (R C : Dictionary h a.d)

theorem hit_inj : Function.Injective (fun p : X × Option Y => hit a S p.1 p.2) :=
  fun _ _ e => Prod.ext (S.rowLabel.injective (congrArg Fmm.Offer.Request.row e))
    (S.colLabel.injective (congrArg Fmm.Offer.Request.col e))

def selected (x : Bits n) := ∃ p : X × Option Y, s.fields x = hit a S p.1 p.2

def angle (x : Bits n) :=
  if e : selected S s x then
    let p := Classical.choose e
    Real.arccos (S.geom.accept (S.geom.common p.1 p.2) p.1 p.2)
  else flag a s R C x

theorem exact_angle {x : Bits n} {i : X} {j : Option Y} (e : s.fields x = hit a S i j) :
    angle S s R C x = Real.arccos (S.geom.accept (S.geom.common i j) i j) := by
  have h : selected S s x := ⟨(i,j),e⟩
  have id : Classical.choose h = (i,j) := hit_inj S ((Classical.choose_spec h).symm.trans e)
  rw [angle,dif_pos h,id]

variable {S R C} (tab : Loaded S R C)

include tab in
theorem angle_close (x : Bits n) : Fmm.Gate.Close a (flag a s R C x) (angle S s R C x) := by
  by_cases live : selected S s x
  · obtain ⟨⟨i,j⟩,e⟩ := live
    rw [exact_angle S s R C e]
    exact (hit_angle s tab e).1
  · simp [angle,live,Fmm.Gate.Close,sq_nonneg]

variable (S R C)
def phase : Particle.Op (Bits n) := Matrix.diagonal fun x => sign (minus a s R C x)

def rounded := coin s.target (flag a s R C) * phase s R C

def calibrated := coin s.target (angle S s R C) * phase s R C

theorem phase_iso : (phase s R C)ᴴ * phase s R C = 1 :=
  Particle.Offer.diagonal_iso (Particle.Offer.neg a)
    (Rack.response a s (fun _ : Unit => R) (fun _ => C)) ()

theorem rounded_iso : (rounded s R C)ᴴ * rounded s R C = 1 :=
  Particle.Offer.turn_iso a s (fun _ : Unit => R) (fun _ => C) ()

variable {S R C}

include tab in
theorem acceptance_error (z : State n) :
    dist ((rounded s R C).toEuclideanLin z) ((calibrated S s R C).toEuclideanLin z) ≤
      Fmm.Gate.allowance a*‖z‖ := by
  rw [rounded,calibrated,apply_mul,apply_mul]
  have e := digit_error s.target _ _ ((phase s R C).toEuclideanLin z)
    (fun x _ => angle_close s tab x)
  rw [norm_of_columns (phase_iso _ _ _)] at e
  exact e

theorem matrix_ket (M : Particle.Op (Bits n)) (x : Bits n) :
    M.toEuclideanLin (ket x) = ∑ y, M y x • ket y := by
  ext y
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,ket,
    EuclideanSpace.basisFun_apply,Pi.single_apply,WithLp.ofLp_sum,Finset.sum_apply,
    mul_ite,smul_eq_mul]

variable (S R C)
theorem calibrated_action (x : Bits n) :
    (calibrated S s R C).toEuclideanLin (ket x) =
      sign (minus a s R C x) •
        ((Real.cos (angle S s R C x) : ℂ) • ket x +
          off (x s.target) (angle S s R C x) • ket (CliffordT.flip s.target x)) := by
  rw [calibrated,apply_mul,show (phase s R C).toEuclideanLin (ket x) =
      sign (minus a s R C x) • ket x by
    rw [matrix_ket]
    simp [phase,Matrix.diagonal_apply,ite_smul]]
  rw [map_smul,matrix_ket,coin_sum]

theorem calibrated_off (x : Bits n) (e : (s.fields x).enabled = false) :
    (calibrated S s R C).toEuclideanLin (ket x) = ket x := by
  have no : ¬ selected S s x := by
    rintro ⟨p,h⟩
    rw [h] at e
    contradiction
  obtain ⟨zero,ph⟩ := disabled (a := a) (R := R) (C := C) s x e
  rw [calibrated_action,angle,dif_neg no,zero,ph]
  simp [sign,off]

variable {S R C}
include tab in
theorem calibrated_hit {i : X} {j : Option Y} {x : Bits n} (e : s.fields x = hit a S i j)
    (blank : x s.target = false) :
    (calibrated S s R C).toEuclideanLin (ket x) =
      (S.geom.good i j:ℂ) • ket x + (S.geom.bad i j:ℂ) • ket (CliffordT.flip s.target x) := by
  have lo := S.geom.accept_nonneg (S.geom.common i j) i j
  have hi := S.geom.accept_bound S.orthogonal.1 (S.geom.common_match i j)
  rw [calibrated_action,exact_angle _ _ _ _ e,blank,(hit_angle s tab e).2,
    Real.cos_arccos (by linarith) (by linarith),smul_add,smul_smul,smul_smul]
  simp only [Geometry.good,Geometry.bad,off,Bool.false_eq_true,↓reduceIte,Real.sin_arccos,
    Complex.ofReal_mul,Tag.sign,sign,apply_ite Complex.ofReal,Complex.ofReal_neg,
    Complex.ofReal_one]

end Fourier.Staircase.Cauchy
