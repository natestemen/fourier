import Fourier.StaircaseExchangeWires

/-!
# Physical basis labels and the two endpoint signs

Each admissible midpoint contributes one bit string and one sign,
computed from strict comparisons of contents. The artificial pole
is unoccupied in both ports, including all terms of a superposition.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Exterior Exterior.Batch FiniteExterior Staircase.Cauchy Far
open DiagramWindow.Ribbon Contents

theorem code_one {A L : Type} [Fintype A] [Fintype L] (e : A ≃ L) (s : A → ℝ) (j : A) :
    (DiagramWindow.Ribbon.code e s).toEuclideanLin (EuclideanSpace.basisFun _ ℂ j) =
      (s j:ℂ) • EuclideanSpace.basisFun _ ℂ (e j) := by
  ext i
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,DiagramWindow.Ribbon.code,
    EuclideanSpace.basisFun_apply,PiLp.single_apply,eq_comm]
  split
  · exact ((Complex.real_smul (x := s j) (z := 1)).trans (mul_one _)).symm
  · rfl

variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] {l : ℕ}
    (S : Fmm.Square a I) (small : l ≤ a.K)

theorem raise_one (z : ℂ) (j : Exterior.Basis I l) :
    Far.raise (z • EuclideanSpace.basisFun _ ℂ j) =
      z • EuclideanSpace.basisFun _ ℂ (Far.occupied j) := by
  rw [Far.raise_rule,map_smul]
  congr 1
  ext i
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Fmm.Square.Pulse.atLabel,
    EuclideanSpace.basisFun_apply,PiLp.single_apply]

def payload (j : Exterior.Basis I l) : Bits (bank a) :=
  encoded (enough a) (Deck.initial (Far.lifted S)) (Far.lifted S).cap (degree small)
    (Far.occupied j)

theorem square_one (z : ℂ) (j : Exterior.Basis I l) :
    Far.code S small (enough a) (z • EuclideanSpace.basisFun _ ℂ j) =
      z • ket (payload S small j) := by
  rw [Far.code,raise_one,Far.load,Antisym.sector,map_smul,map_smul,map_smul]
  exact congrArg (z • ·) (encoded_at (enough a) (Deck.initial (Far.lifted S))
    (Far.lifted S).cap (degree small) (Far.occupied j))

theorem payload_injective : Function.Injective (payload S small) := by
  intro i j h
  have same := (encoded (enough a) (Deck.initial (Far.lifted S))
    (Far.lifted S).cap (degree small)).injective h
  apply Subtype.ext
  ext u
  rw [← Far.hit,← Far.hit j,same]

namespace Ribbon

variable {m k h v N : ℕ} {K : Shape m} {B : Shape (m+k+h)} (H : Ribbon a K B v N)

def sourceBits : DiagramWindow.Ribbon.Source .horizontal K B ↪ Bits (bank a) :=
  (inLabels H.thin H.deg).toEmbedding.trans ⟨payload H.geometry H.degree,payload_injective _ _⟩

def targetBits : Target .horizontal K B ↪ Bits (bank a) :=
  (outLabels H.thin H.deg).toEmbedding.trans ⟨payload H.geometry H.degree,payload_injective _ _⟩

theorem source_one (R : DiagramWindow.Ribbon.Source .horizontal K B) :
    H.enter (EuclideanSpace.basisFun _ ℂ R) =
      ((-1:ℂ)^beforeCount K.val B.val (inLabels H.thin H.deg R)) •
        ket (payload H.geometry H.degree (inLabels H.thin H.deg R)) := by
  have first := code_one (inLabels H.thin H.deg) inputSign R
  rw [before_phase H.thin H.deg R,Complex.ofReal_pow,Complex.ofReal_neg,Complex.ofReal_one] at first
  exact (congrArg (Far.code H.geometry H.degree (enough a)) first).trans
    (square_one H.geometry H.degree _ _)

theorem target_one (T : Target .horizontal K B) :
    H.leave (EuclideanSpace.basisFun _ ℂ T) =
      ((-1:ℂ)^afterCount K.val B.val h (outLabels H.thin H.deg T)) •
        ket (payload H.geometry H.degree (outLabels H.thin H.deg T)) := by
  have first := code_one (outLabels H.thin H.deg) (fun t => outputSign t v) T
  rw [after_phase H.thin H.deg T,Complex.ofReal_pow,Complex.ofReal_neg,Complex.ofReal_one] at first
  exact (congrArg (Far.code H.geometry H.degree (enough a)) first).trans
    (square_one H.geometry H.degree _ _)

end Ribbon
end Fourier.Staircase.Exchange.Hardware
