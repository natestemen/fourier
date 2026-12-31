import Fourier.StaircaseCauchyLane

/-!
# Uniform descriptors on the actual lane bits

There are exactly 2^g available positions. Arbitrary unused positions
occur with the same amplitude as real tags. Their empty trees therefore
contribute to the two private failure spaces.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean.Compare FiniteExterior Exterior Exterior.Batch Fmm.LaunchCost
variable {a : Plan} {n d : ℕ}

def address (a : Plan) (l : Fin a.J) := Digit.binary (g a) l.val

theorem value_address (l : Fin a.J) : value (address a l) = l.val :=
  Digit.binary_value _ _ l.isLt

theorem address_inj (a : Plan) : Function.Injective (address a) :=
  fun i j e => Fin.ext (by rw [←value_address i,←value_address j,e])

theorem address_zero (a : Plan) :
    address a ⟨0,Fmm.J_one a⟩ = (fun _ => false) := by
  apply Digit.value_injective
  rw [value_address]
  simp [Boolean.Arithmetic.value_sum]

theorem address_onto (a : Plan) : Function.Surjective (address a) := by
  intro x
  refine ⟨⟨value x,value_lt x⟩,Digit.value_injective ?_⟩
  rw [value_address]

theorem descriptor_weight (a : Plan) :
    halfRoot ^ g a = 1/(Real.sqrt (a.J:ℝ) : ℂ) := by
  have h := Hadamard.normalization 1 (g a)
  simp only [Seed.weight,Seed.Keys,Fintype.card_fun,Fintype.card_fin] at h
  simpa [Plan.J,g,one_div] using h

theorem spread_basis (a : Plan) (desc : Fin (g a) ↪ Fin n) (x : Bits n)
    (blank : ∀ i, x (desc i) = false) :
    eval (Hadamard.spread desc) (ket x) =
      ∑ l : Fin a.J, (1/(Real.sqrt (a.J:ℝ) : ℂ)) • ket (fill desc x (address a l)) := by
  ext y
  rw [WithLp.ofLp_sum,Finset.sum_apply]
  have out (z : Bits (g a)) : SameOutside desc x (fill desc x z) :=
    fun i hi => (fill_outside _ _ _ _ hi).symm
  by_cases e : SameOutside desc x y
  · obtain ⟨l,hl⟩ := address_onto a (y ∘ desc)
    have eq (i : Fin a.J) : y = fill desc x (address a i) ↔ l = i := by
      have same : SameOutside desc y (fill desc x (address a i)) :=
        fun j hj => (e j hj).symm.trans (out _ j hj)
      rw [same.eq_iff desc,← hl,
        show fill desc x (address a i) ∘ desc = address a i from funext fun j => fill_apply _ _ _ _,
        (address_inj a).eq_iff]
    rw [ket,Hadamard.entry desc x y blank e,descriptor_weight]
    simp only [ket,PiLp.smul_apply,EuclideanSpace.basisFun_apply,PiLp.single_apply,
      eq,smul_eq_mul,mul_ite,mul_one,mul_zero,Finset.sum_ite_eq,Finset.mem_univ,if_true]
  · unfold SameOutside at e
    push Not at e
    obtain ⟨j,hj,ne⟩ := e
    have h : ¬∃ i, desc i = j := by simpa using hj
    rw [Hadamard.spread,ket,column_outside _ _ _ _ _ h ne]
    symm
    refine Finset.sum_eq_zero fun i _ => ?_
    have no : y ≠ fill desc x (address a i) := fun hy =>
      ne ((out _ j h).trans (congrFun hy j).symm)
    rw [PiLp.smul_apply,ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,if_neg no,smul_zero]

end Fourier.Staircase.Cauchy
