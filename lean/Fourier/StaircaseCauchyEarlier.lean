import Fourier.StaircaseCauchyCompact

/-!
# Cumulative queries at the original request positions

Use the same record order as the equality gather. A single segment
on the sorted array gives inclusive prefix sums because the sources
at a tied key precede every request at that key.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Comparator Finset
namespace Earlier

variable {I : Type} (key : I → ℤ) (ask : I → Bool) (value : I → ℕ)
    (v : ℕ → I) {n : ℕ}

theorem partialSum (m : ℕ) (h : m ≤ n) :
    accum (fun _ => 0) value v m =
      (0,∑ i : Fin n, if i.val < m then value (v i) else 0) := by
  induction m with
  | zero => simp [accum]
  | succ m ih =>
    have e (i : Fin n) : (if i.val < m+1 then value (v i) else 0) =
        (if i.val < m then value (v i) else 0) +
          (if i = (⟨m,h⟩ : Fin n) then value (v m) else 0) := by
      by_cases u : i.val = m
      · simp [u,Fin.ext_iff]
      · by_cases lt : i.val < m <;> simp [Fin.ext_iff,u,lt,show i.val < m+1 ↔ i.val < m by omega]
    simp only [e,sum_add_distrib]
    simp [accum,Segmented.step,ih (by omega)]

theorem sorted {j : ℕ} (hj : j < n) (ord : Ordered (Comparator.rank key ask) id v n)
    (z : ∀ i < n, ask (v i) = true → value (v i) = 0)
    (active : ask (v j) = true) :
    (accum (fun _ => 0) value v (j+1)).2 =
      ∑ i : Fin n, if key (v i) ≤ key (v j) then value (v i) else 0 := by
  rw [partialSum value v _ hj]
  dsimp only
  apply sum_congr rfl
  intro i _
  rcases lt_trichotomy i.val j with h|h|h
  · have u := ord i j h hj
    simp [Comparator.rank,active] at u
    have : key (v i) ≤ key (v j) := by cases ask (v i) <;> simp_all <;> omega
    rw [if_pos (by omega),if_pos this]
  · simp [h]
  · have u := ord j i h i.isLt
    simp [Comparator.rank,active] at u
    rw [if_neg (by omega)]
    split
    · next e =>
      have t : ask (v i) = true := by
        cases d : ask (v i) <;> simp [d] at u ⊢
        omega
      exact (z i i.isLt t).symm
    · rfl

theorem original {s : Comparator.Net} (support : Supported id n s)
    (ord : Ordered (Comparator.rank key ask) id (run (Comparator.rank key ask) s v) n)
    (z : ∀ i < n, ask (v i) = true → value (v i) = 0)
    (j : Fin n) (active : ask (v j) = true) :
    (accum (fun _ => 0) value (run (Comparator.rank key ask) s v)
      ((route (Comparator.rank key ask) s v).symm j + 1)).2 =
      ∑ i : Fin n, if key (v i) ≤ key (v j) then value (v i) else 0 := by
  let r := Comparator.rank key ask
  let a := run r s v
  let k := (route r s v).symm j
  have past : a k = v j := by simp [a,k,routed]
  have hk : k < n := (route_lt_iff r v support k).mp (by simp [k])
  have empty (i : ℕ) (hi : i < n) (e : ask (a i) = true) : value (a i) = 0 := by
    rw [show a i = v (route r s v i) from routed _ _ _ _] at e ⊢
    exact z _ ((route_lt_iff r v support i).mpr hi) e
  refine (sorted key ask value a hk ord empty (by rw [past,active])).trans ?_
  rw [past,← Equiv.sum_comp (finiteRoute r v support)
    (fun i : Fin n => if key (v i) ≤ key (v j) then value (v i) else 0)]
  apply sum_congr rfl
  intro i _
  rw [show a i = v (route r s v i) from routed _ _ _ _]
  rfl

end Earlier
end Cuts
end Fourier.Staircase.Cauchy
