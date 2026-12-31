import Fourier.StaircaseExchangeAlphabet

/-!
# Coherent change of encoding from the individual labels

Grouping amplitudes first by the unchanging header and then by the
outside assignment gives the direct sum used by the physical walk.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Exterior.Batch Staircase.Cauchy

variable {m N p r n t c q : ℕ} {D : Processor m N p r n}
    {ι : Type} [Fintype ι] {U V : ι → Frame}

theorem code_sum (E : Layout U n) (x : Family U) :
    code E x = ∑ i, ∑ j, x i j • ket (E ⟨i,j⟩) := by
  let data : EuclideanSpace ℂ (Labels U) := WithLp.toLp 2 fun z => x z.1 z.2
  change Code.encode E data = _
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr data,map_sum,Fintype.sum_sigma]
  simp only [map_smul,Code.basis,EuclideanSpace.basisFun_repr]
  rfl

namespace Alphabet
variable (B : Alphabet D) (h : ι ↪ Bits t) (fit : Room m c q U) (T : Row m U V)
    {F G : Circuit (n+(t+file m c q))}

theorem load (test : ∀ i, B.enter c q (h i) F (T i)) (x : Family U) :
    eval F (code (place n h fit) x) =
      Hardware.pack (labels h fit T) ((D.build T).input x) := by
  rw [code_sum,Hardware.pack,Fintype.sum_sigma]
  simp only [map_sum,map_smul]
  exact Finset.sum_congr rfl fun i _ => B.enter_sum c q (h i) F (T i) (test i) (x i)

theorem unload (test : ∀ i, B.leave c q (h i) G (T i)) (x : Family V) :
    eval G (code (place n h (next_room fit T)) x) =
      Hardware.pack (labels h fit T) ((D.build T).output x) := by
  rw [code_sum,Hardware.pack,Fintype.sum_sigma]
  simp only [map_sum,map_smul]
  exact Finset.sum_congr rfl fun i _ => B.leave_sum c q (h i) G (T i) (test i) (x i)

def adapters (first : ∀ i, B.enter c q (h i) F (T i))
    (last : ∀ i, B.leave c q (h i) G (T i)) :
    (D.build T).Adapters (place n h fit) (place n h (next_room fit T)) where
  tag := labels h fit T
  before := F
  after := G
  enter x := by
    rw [B.load h fit T first,dist_self]
    exact mul_nonneg (tol_nonneg _) (norm_nonneg _)
  leave x := by
    rw [B.unload h fit T last,dist_self]
    exact mul_nonneg (tol_nonneg _) (norm_nonneg _)

theorem fitted_step {k : ℕ} (first : ∀ i, B.enter c q (h i) F (T i))
    (last : ∀ i, B.leave c q (h i) G (T i)) (cost : F.length+G.length ≤ k) :
    fitted ι D (t+file m c q) k T (place n h fit) (place n h (next_room fit T))
      (Hardware.framed _ D.word F G) :=
  ⟨B.adapters h fit T first last,rfl,cost⟩

end Alphabet
end Fourier.Staircase.Exchange.OpenRun
