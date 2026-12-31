import Fourier.StaircaseExchangeTable

/-!
# Exact action and cleanup of the pending-register circuit

The amplitude identity determines the full output ket by unitarity.
It therefore rules out any leakage into dirty check bits, including
on superpositions with different split points and real word lengths.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Exchange.Pending
open CliffordT RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel

variable {r q c : ℕ} {l k : List RectangleSchedule.Cell}

theorem unit_charge (Z : Plan r) (U : BitTable l) (q : ℕ) :
    conj (hitPhase Z U 0 q)*hitPhase Z U 0 q = 1 := by
  simp [hitPhase,← mul_pow]

variable (Z : Plan r) (U : BitTable l) (V : BitTable k)
    (first : Z.a = 0) (last : Z.c = r) (lcap : Z.b ≤ c) (rcap : r-Z.b ≤ c)

include first last lcap rcap in
theorem clean (α : ℂ) :
    eval (word c q) (EuclideanSpace.single (input c q Z U) α) =
      EuclideanSpace.single (moved c q Z U) (hitPhase Z U 0 q * α) := by
  refine ext_inner_right ℂ fun x => ?_
  obtain ⟨u,rfl⟩ := (eval (word c q)).surjective x
  rw [LinearIsometryEquiv.inner_map_map,EuclideanSpace.inner_single_left,
    EuclideanSpace.inner_single_left,applied Z U first last lcap rcap,map_mul]
  rw [mul_comm _ (conj α),mul_assoc,← mul_assoc (conj _) (hitPhase _ _ _ _),
    unit_charge,one_mul]

def matrix (c q : ℕ) (Z : Plan r) (U : BitTable l) (V : BitTable k) :=
  eval (word c q) (EuclideanSpace.single (input c q Z U) 1) (output c q Z V)

include first last lcap rcap in
theorem matrix_entry :
    matrix c q Z U V = if Transit Z U V 0 q then hitPhase Z U 0 q else 0 := by
  rw [matrix,clean Z U first last lcap rcap,PiLp.single_apply,mul_one]
  by_cases h : Transit Z U V 0 q
  · rw [if_pos h,if_pos ((wire_order Z U V first last lcap rcap).mpr h).symm]
  · rw [if_neg h,if_neg fun e => h ((wire_order Z U V first last lcap rcap).mp e.symm)]

theorem superposition {ι : Type} [Fintype ι] {width : ι → ℕ}
    {cells : ι → List RectangleSchedule.Cell} (Z : ∀ i, Plan (width i))
    (U : ∀ i, BitTable (cells i)) (a : ι → ℂ)
    (first : ∀ i, (Z i).a = 0) (last : ∀ i, (Z i).c = width i)
    (lcap : ∀ i, (Z i).b ≤ c) (rcap : ∀ i, width i - (Z i).b ≤ c) :
    eval (word c q) (∑ i, EuclideanSpace.single (input c q (Z i) (U i)) (a i)) =
      ∑ i, EuclideanSpace.single (moved c q (Z i) (U i)) (hitPhase (Z i) (U i) 0 q * a i) := by
  rw [map_sum]
  exact Finset.sum_congr rfl fun i _ => clean _ _ (first i) (last i) (lcap i) (rcap i) _

end Fourier.Staircase.Exchange.Pending
