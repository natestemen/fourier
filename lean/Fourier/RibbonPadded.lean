import Fourier.RibbonCoordinates
import Fourier.RibbonPhases
import Fourier.PaddedSector

/-!
# Padded physical exterior word for a signed ribbon

The midpoint bases are encoded by their ordered component subsets,
including both tableau signs. The same padded operation is used at
every degree. The error is measured on the whole output state.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Exterior CliffordT CliffordT.Antisym CliffordT.Boolean.Arithmetic.Transfer
    FiniteExterior Hybrid Finset

section Signs
variable {A C : Type} (e : A ≃ C) (s : A → ℝ)

def code : Matrix C A ℂ := Matrix.of fun i x => if e x = i then (s x : ℂ) else 0

theorem code_columns [Fintype C] [DecidableEq A] (unit : ∀ x, s x ^ 2 = 1) :
    (code e s)ᴴ * code e s = 1 := by
  ext x y
  simp only [Matrix.mul_apply,Matrix.conjTranspose_apply,code,Matrix.of_apply,
    mul_ite,mul_zero,sum_ite_eq,mem_univ,↓reduceIte]
  rw [Matrix.one_apply,e.injective.eq_iff]
  split
  · subst y
    simp [← sq,← Complex.ofReal_pow,unit]
  · simp

end Signs

variable {m k h v N q : ℕ} {K : Shape m} {B : Shape (m+k+h)}
    (thin : Thin K.val B.val) (deg : h = (links K.val B.val).card + v)
    {a : Plan} (area : B.val.card ≤ N) (range : 2*N < 2^a.d)
    (size : Fintype.card (Component K.val B.val) ≤ a.K)

def sourceCode := code (inLabels thin deg) inputSign
def targetCode := code (outLabels thin deg) (fun S => outputSign S v)

theorem source_columns : (sourceCode thin deg)ᴴ * sourceCode thin deg = 1 :=
  code_columns _ _ inputSign_sq

theorem target_columns : (targetCode thin deg)ᴴ * targetCode thin deg = 1 :=
  code_columns _ _ fun S => outputSign_sq S v

include thin deg size in
theorem degree_le (R : Source .horizontal K B) : v ≤ a.K := by
  let t := inLabels thin deg R
  exact t.property.symm.le.trans ((card_le_univ _).trans size)

theorem reduction :
    compound v (square area range size).geom.matrix * sourceCode thin deg =
      targetCode thin deg * matrix .horizontal K B := by
  ext i R
  obtain ⟨S,rfl⟩ := (outLabels thin deg).surjective i
  simp only [Matrix.mul_apply,sourceCode,targetCode,code,Matrix.of_apply,
    mul_ite,mul_zero,ite_mul,zero_mul,Equiv.apply_eq_iff_eq,sum_ite_eq,sum_ite_eq',
    mem_univ,↓reduceIte]
  rw [particle,factorization thin deg]
  change _ = (outputSign S v : ℂ) *
    (((outputSign S v * inputSign R : ℝ) : ℂ) *
      compound v (Cauchy.Square.transform (x K.val B.val) (y K.val B.val))
        (outLabels thin deg S) (inLabels thin deg R))
  rw [Complex.ofReal_mul,← mul_assoc,← mul_assoc,← sq,← Complex.ofReal_pow,
    outputSign_sq,Complex.ofReal_one,one_mul,mul_comm]

variable (fit : wires a.height (Antisym.bits a) ≤ q)

def entry (hk : v ≤ a.K) (z : Space (Source .horizontal K B)) : State q :=
  sector a fit size hk ((sourceCode thin deg).toEuclideanLin z)

def exit (hk : v ≤ a.K) (z : Space (Target .horizontal K B)) : State q :=
  sector a fit size hk ((targetCode thin deg).toEuclideanLin z)

theorem placed_error {G : Circuit q}
    (act : Acts a fit size size G (square area range size).geom.matrix)
    (hk : v ≤ a.K) (z : Space (Source .horizontal K B)) :
    dist (eval (sandwich fit G) (entry thin deg size fit hk z))
      (exit thin deg size fit hk ((matrix .horizontal K B).toEuclideanLin z)) ≤ tol a.r * ‖z‖ := by
  have t := sector_error a fit size size (square area range size).orthogonal.1 act hk
    ((sourceCode thin deg).toEuclideanLin z)
  rw [norm_of_columns (source_columns thin deg),← apply_mul,reduction thin deg,apply_mul] at t
  exact t

include thin deg size in
theorem target_degree_le (S : Target .horizontal K B) : v ≤ a.K := by
  let t := outLabels thin deg S
  exact t.property.symm.le.trans ((card_le_univ _).trans size)

theorem reverse_error {G : Circuit q}
    (act : Acts a fit size size G (square area range size).geom.matrix)
    (hk : v ≤ a.K) (z : Space (Target .horizontal K B)) :
    dist (eval (CliffordT.reverse (sandwich fit G)) (exit thin deg size fit hk z))
      (entry thin deg size fit hk ((matrix .horizontal K B)ᴴ.toEuclideanLin z)) ≤
        tol a.r * ‖z‖ := by
  have t := placed_error thin deg area range size fit act hk ((matrix .horizontal K B)ᴴ.toEuclideanLin z)
  have iso : ((matrix .horizontal K B)ᴴ)ᴴ * (matrix .horizontal K B)ᴴ = 1 := by
    rw [Matrix.conjTranspose_conjTranspose,rows]
  have identity : (1 : Matrix (Target .horizontal K B) _ ℂ).toEuclideanLin z = z := by
    simp
  rw [norm_of_columns iso,← apply_mul,rows,identity] at t
  rw [eval_reverse,← (eval (sandwich fit G)).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact t

end Fourier.DiagramWindow.Ribbon
