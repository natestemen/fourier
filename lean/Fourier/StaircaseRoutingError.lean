import Fourier.StaircaseRoutingRates

/-!
# Operator error on superpositions of schedules

Every value of the name register specifies a subspace containing all
payloads, including entangled ones. The comparison words operate only
on the payloads. Errors for distinct name values therefore have disjoint
support and combine with the maximum of the per-sector error bounds.
-/

noncomputable section
namespace Fourier.Staircase.Routing
open CliffordT

variable {n m r k s D C : ℕ} {x : Bits n}

def sector (m r k : ℕ) (x : Bits n) : Submodule ℂ (State (n+k+m*r)) :=
  Submodule.span ℂ (Set.range fun y : ℕ → Bits r => ket (image m k x y))

theorem sector_ket (y : ℕ → Bits r) :
    ket (image m k x y) ∈ sector m r k x :=
  Submodule.subset_span ⟨y,rfl⟩

variable {ψ : State (n+k+m*r)}

theorem Same.extend {gs hs : Circuit (n+k+m*r)} (h : Same m r k x gs hs)
    (inside : ψ ∈ sector m r k x) : eval gs ψ = eval hs ψ := by
  induction inside using Submodule.span_induction with
  | mem v hv => obtain ⟨y,rfl⟩ := hv; exact h y
  | zero => simp
  | add u v _ _ a b => rw [map_add,map_add,a,b]
  | smul c u _ a => rw [map_smul,map_smul,a]

theorem sector_event (e : Event m r) (inside : ψ ∈ sector m r k x) :
    eval (e.direct (n+k)) ψ ∈ sector m r k x := by
  induction inside using Submodule.span_induction with
  | mem v hv =>
    obtain ⟨y,rfl⟩ := hv
    rw [Event.direct,expand]
    refine Submodule.sum_mem _ fun z _ => Submodule.smul_mem _ _ ?_
    rw [image_write]
    exact sector_ket _
  | zero => rw [map_zero]; exact Submodule.zero_mem _
  | add u v _ _ a b => rw [map_add]; exact Submodule.add_mem _ a b
  | smul c u _ a => rw [map_smul]; exact Submodule.smul_mem _ _ a

theorem sector_direct (es : List (Event m r)) (inside : ψ ∈ sector m r k x) :
    eval (direct (n+k) es) ψ ∈ sector m r k x := by
  induction es generalizing ψ with
  | nil => exact inside
  | cons e es ih =>
    rw [direct_cons,eval_append]
    exact ih (sector_event e inside)

theorem sector_zero (inside : ψ ∈ sector m r k x) (v : Bits (n+k+m*r))
    (outside : v ∘ Boolean.front n k (m*r) ≠ x) : ψ v = 0 := by
  induction inside using Submodule.span_induction with
  | mem z hz =>
    obtain ⟨y,rfl⟩ := hz
    have ne : v ≠ image m k x y := by
      rintro rfl; exact outside (Boolean.front_in x _)
    simp [ket,EuclideanSpace.basisFun_apply,ne]
  | zero => rfl
  | add u v _ _ a b => rw [PiLp.add_apply,a,b,add_zero]
  | smul c u _ a => rw [PiLp.smul_apply,a,smul_zero]

variable {ι : Type*} [Fintype ι] {labels : ι → Bits n}

theorem sector_norm (inj : Function.Injective labels) {v : ι → State (n+k+m*r)}
    (inside : ∀ i, v i ∈ sector m r k (labels i)) :
    ‖∑ i, v i‖^2 = ∑ i, ‖v i‖^2 := by
  classical
  simp only [PiLp.norm_sq_eq_of_L2,WithLp.ofLp_sum,Finset.sum_apply]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases hb : ∃ i, b ∘ Boolean.front n k (m*r) = labels i
  · obtain ⟨i,hi⟩ := hb
    have zero (j : ι) (hj : j ≠ i) : v j b = 0 :=
      sector_zero (inside j) b (fun ht => hj (inj (ht.symm.trans hi)))
    rw [Fintype.sum_eq_single i zero,Fintype.sum_eq_single i]
    intro j hj; simp [zero j hj]
  · push Not at hb
    simp [fun i => sector_zero (inside i) b (hb i)]

/-- Each estimate is an operator bound on the actual sector input,
including every payload and spectator wire. -/
theorem sector_error (hm : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (ts : List (Batch n m r D C s k)) (inj : Function.Injective labels)
    (es : ι → List (Event m r)) (laws : ∀ i, Executes ts (labels i) (es i))
    (u v : ι → State (n+tape s D C+m*r))
    (src : ∀ i, u i ∈ sector m r (tape s D C) (labels i))
    (dst : ∀ i, v i ∈ sector m r (tape s D C) (labels i))
    {δ : ℝ} (pos : 0 ≤ δ)
    (err : ∀ i, dist (eval (direct (n+tape s D C) (es i)) (u i)) (v i) ≤ δ*‖u i‖) :
    dist (eval (emit hm hk hs ts) (∑ i, u i)) (∑ i, v i) ≤ δ * ‖∑ i, u i‖ := by
  let w (i : ι) := eval (direct (n+tape s D C) (es i)) (u i)
  have run (i : ι) : eval (emit hm hk hs ts) (u i) = w i :=
    ((laws i).correct hm hk hs).extend (src i)
  have inside (i : ι) : w i - v i ∈ sector m r (tape s D C) (labels i) :=
    Submodule.sub_mem _ (sector_direct (es i) (src i)) (dst i)
  rw [map_sum,dist_eq_norm_sub,←Finset.sum_sub_distrib]
  simp only [run]
  apply le_of_sq_le_sq _ (mul_nonneg pos (norm_nonneg _))
  rw [sector_norm inj inside,mul_pow,sector_norm inj src,Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [←mul_pow]
  have hh := pow_le_pow_left₀ dist_nonneg (err i) 2
  rw [dist_eq_norm_sub] at hh
  exact hh

end Fourier.Staircase.Routing
