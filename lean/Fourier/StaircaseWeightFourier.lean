import Fourier.StaircaseWeightCut
import Fourier.StaircaseWeightBank
import Fourier.GridExecution

/-!
# The ordinary Fourier sweep split at the staircase

The physical basis on either side of the pivot is the ordinary singleton
frontier. The second region uses exactly the complementary route. A pair
of row and column permutations relabels the input and the corresponding
two Young actions undo them on the output.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut
open Young RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid Strip Carrier.Circuit Contents

variable {n : ℕ}

def input (a b : GroupN n) := renameSpace (route a b)

theorem input_apply (a b : GroupN n) (v : GroupN n → ℂ) (g : GroupN n) :
    input a b v g = v (a⁻¹ * g * b) := by
  change v ((a⁻¹ * g) * (b⁻¹)⁻¹) = _
  rw [inv_inv]

theorem input_mul (a b x y : GroupN n) (v : GroupN n → ℂ) :
    input a b (input x y v) = input (a*x) (b*y) v := by
  funext g
  simp only [input_apply,mul_inv_rev,mul_assoc]

theorem input_one (v : GroupN n → ℂ) : input 1 1 v = v := by
  funext g
  simp [input_apply]

/-- The inverse relabeling acts only on P and Q, as verified entrywise
below. The equivalence is specified by conjugation for convenience. -/
def output (a b : GroupN n) :=
  ((fourier n).symm.trans (input a b)).trans (fourier n)

theorem output_at (a b : GroupN n) (v : GroupN n → ℂ) :
    output a b (fourier n v) = fourier n (input a b v) := by
  rw [output,LinearEquiv.trans_apply,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply]

theorem output_formula (a b : GroupN n) (v : Label n → ℂ) (μ : Shape n) (P Q : Tableau μ) :
    output a b v ⟨μ,P,Q⟩ = ∑ T : Tableau μ, ∑ S : Tableau μ,
      ((representation n).rep μ a P S : ℂ) * ((representation n).rep μ b Q T : ℂ) *
        v ⟨μ,S,T⟩ := by
  obtain ⟨v,rfl⟩ := (fourier n).surjective v
  rw [output_at]
  exact covariance _ _ _ _ _ _

theorem split_output (a b : GroupN n) (v : Label n → ℂ) :
    output a b v = output a 1 (output 1 b v) := by
  obtain ⟨v,rfl⟩ := (fourier n).surjective v
  rw [output_at,output_at,output_at,input_mul,mul_one,one_mul]

structure Branch (n : ℕ) where
  keys : Keys n
  image : GroupN n
  domain : GroupN n

namespace Branch

variable (r : Branch n) (s : Orientation)

def seam := r.keys.split.choose
def reached : Reachable n r.seam r.keys.after := r.keys.split.choose_spec.1
def tail : Route n r.seam r.keys.after (finalPath n n) := r.keys.split.choose_spec.2

abbrev State := (grid s).Cut r.seam r.keys.after

def left : (GroupN n → ℂ) ≃ₗ[ℂ] (r.State s → ℂ) :=
  (input r.image r.domain).trans (anyCut s r.reached)

/-- An order change inside the remaining table is unnecessary. -/
def rest : (r.State s → ℂ) ≃ₗ[ℂ] ((grid s).Cut (finalPath n n) [] → ℂ) :=
  transfer s r.reached r.tail (by rw [List.append_nil])

def read : (((grid s).Cut (finalPath n n) [] → ℂ)) →ₗ[ℂ] (Label n → ℂ) where
  toFun v l := v (Chunks.lastLabel s l)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def right : (r.State s → ℂ) →ₗ[ℂ] (Label n → ℂ) :=
  (output r.image⁻¹ r.domain⁻¹).toLinearMap.comp ((read s).comp (r.rest s).toLinearMap)

theorem finish (v : GroupN n → ℂ) :
    read s (r.rest s (anyCut s r.reached v)) = fourier n v := by
  rw [rest,transfer_apply]
  exact funext (Chunks.terminal s v)

theorem endpoints (v : GroupN n → ℂ) : r.right s (r.left s v) = fourier n v := by
  simp only [right,left,LinearEquiv.trans_apply,LinearMap.comp_apply,LinearEquiv.coe_coe]
  rw [finish,output_at,input_mul,inv_mul_cancel,inv_mul_cancel,input_one]

/-- The physical relabeling transports every position permutation by
conjugation. This identity includes pending matching coordinates. -/
def atBand {k : ℕ} (row col : GroupN k →* GroupN n) : Bands.CutActions k (r.State s) :=
  fun A j g =>
    let p := (Reading.band .horizontal (Reading.first j) (Reading.width j) A).embed g
    ((anyCut s r.reached).symm.trans (input (r.image * row p * r.image⁻¹)
      (r.domain * col p * r.domain⁻¹))).trans (anyCut s r.reached)

theorem atBand_across {k : ℕ} (row col : GroupN k →* GroupN n) (w : ℕ) :
    Bands.AtCut w (fun g => input (row g) (col g)) (r.atBand s row col)
      (r.left s).toLinearMap := by
  intro A j _ g v
  simp only [atBand,left,LinearEquiv.coe_coe,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply,
    Bands.intervalAction,input_mul,mul_assoc,inv_mul_cancel,mul_one]

end Branch
end Fourier.Staircase.Cut
