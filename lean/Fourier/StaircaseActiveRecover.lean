import Fourier.StaircaseActiveBoundary

/-!
# Exact intermediate images of the machine

On a physical boundary represented in the final frontier, the
corresponding initial frontier defines a linear isometry. This works
even when the chosen amplitude decompositions are specified pointwise.
The cost of approximating the change of frontier is handled by the
public open circuit, separately from the ideal images constructed here.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {ι : Type} [Fintype ι] {m c q d n N p r u : ℕ}

def innerCode (N p r u : ℕ) (z : ι ↪ Bits d) (P : ι → Panel m c q) :
    Source P →ₗ[ℂ] State (total N p r m u d c q) where
  toFun := input N p r u z P
  map_add' x y := by simp only [input,Pi.add_apply,add_smul,Finset.sum_add_distrib]
  map_smul' k x := by
    simp only [input,Pi.smul_apply,RingHom.id_apply,Finset.smul_sum,smul_smul,smul_eq_mul]

def outerCode (N p r u : ℕ) (z : ι ↪ Bits d) (P : ι → Panel m c q) :
    Source P →ₗ[ℂ] State (total N p r m u d c q) where
  toFun x := output N p r u z P (transform P x)
  map_add' x y := by
    have h : transform P (x + y) = transform P x + transform P y :=
      funext fun i => map_add (rectangle (P i).signs) (x i) (y i)
    rw [h]
    simp only [output,Pi.add_apply,add_smul,Finset.sum_add_distrib]
  map_smul' k x := by
    have h : transform P (k • x) = k • transform P x :=
      funext fun i => map_smul (rectangle (P i).signs) k (x i)
    rw [h]
    simp only [output,Pi.smul_apply,RingHom.id_apply,Finset.smul_sum,smul_smul,smul_eq_mul]

variable (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)
    (z : ι ↪ Bits d) (P : ι → Panel m c q)
include K small pos ops

theorem norm (x : Source P) :
    ‖innerCode N p r u z P x‖ = ‖outerCode N p r u z P x‖ := by
  change ‖input N p r u z P x‖ = ‖output N p r u z P (transform P x)‖
  rw [← start K small pos ops,← finish K small pos ops]
  let D := grid K small pos ops z P
  have e := (paths D.panel).preserve D.left D.right x
  rw [D.action] at e
  exact e.symm

theorem compare (x y : Source P) (h : outerCode N p r u z P x = outerCode N p r u z P y) :
    innerCode N p r u z P x = innerCode N p r u z P y := by
  rw [← sub_eq_zero,← map_sub,← norm_eq_zero,norm K small pos ops,map_sub,h,sub_self,norm_zero]

variable (A : Point N (total N p r m u d c q)) (f : Logical N → Source P)
    (e : ∀ ψ, A.view ψ = outerCode N p r u z P (f ψ))

def recover (pc : Machine.Config) : Point N (total N p r m u d c q) where
  pc := pc
  view :=
    { toFun := fun ψ => innerCode N p r u z P (f ψ)
      map_add' := by
        intro ψ φ
        rw [← map_add]
        apply compare K small pos ops
        rw [map_add,← e,← e,← e,map_add]
      map_smul' := by
        intro k ψ
        rw [RingHom.id_apply,← map_smul]
        apply compare K small pos ops
        rw [map_smul,← e,← e,map_smul]
      norm_map' := by
        intro ψ
        change ‖innerCode N p r u z P (f ψ)‖ = _
        rw [norm K small pos ops,← e,A.view.norm_map] }

theorem images (pc : Machine.Config) :
    (grid K small pos ops z P).Images (recover K small pos ops z P A f e pc) A := by
  intro ψ
  exact ⟨f ψ,(start K small pos ops z P _).symm,
    (e ψ).trans (finish K small pos ops z P _).symm⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
