import Fourier.StaircaseCauchyMoveNormal

/-!
# The updated cache is canonical and contains all new drops
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move
open Finset

theorem last_position {a : Plan} (u : Lane a → ℕ) (k : ℕ) (hit : ∃ i, u i = k) :
    ∃ i, Last u i ∧ u i = k := by
  let s := univ.filter (fun i => u i = k)
  obtain ⟨j,e⟩ := hit
  have ne : s.Nonempty := ⟨j,mem_filter.mpr ⟨mem_univ _,e⟩⟩
  let t := s.max' ne
  have ht : u t = k := (mem_filter.mp (max'_mem s ne)).2
  exact ⟨t,fun i hi => le_max' s i (mem_filter.mpr ⟨mem_univ _,hi.trans ht⟩),ht⟩

theorem clean_ok {a : Plan} (D : YoungDiagram) (u : Lane a → ℕ) (i : Lane a)
    (p : 0 < (cleanRow D u i).height) :
    Last u i ∧ Survives D (u i) ∧ (cleanRow D u i).height = u i := by
  unfold cleanRow at p ⊢
  split at p
  · next h => rw [if_pos h]; exact ⟨h.1,h.2,rfl⟩
  · exact (Nat.not_lt_zero _ p).elim

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include ha hp endFit in
theorem witnessed (k : ℕ) (good : Survives E k) :
    ∃ i, keys a hd D A inc P i = k := by
  by_contra! bad
  let π := perm a hd (input a D A inc P)
  have e := updated ha hp endFit π good.1
  have z : bucket (combined A P ∘ π) k = 0 :=
    Finset.sum_eq_zero (fun i _ => if_neg (bad i))
  rw [z,Nat.zero_mod] at e
  exact (ne_of_gt good.2) e.symm

include ha hp small endFit in
theorem normal : Normal E (out a hd D E A inc P) := by
  let u := keys a hd D A inc P
  let π := rev a hd (input a D A inc P)
  refine ⟨descending hd ha hp small endFit,?_,?_,?_,?_⟩
  · intro i
    change (cleanRow E u (π i)).width = drop E (cleanRow E u (π i)).height
    unfold cleanRow
    split
    · rfl
    · simp [drop]
  · intro i p
    obtain ⟨_,s,e⟩ := clean_ok E u (π i) p
    exact e.symm ▸ s
  · intro k good
    obtain ⟨i,l,e⟩ := last_position u k (witnessed (inc := inc) hd ha hp endFit k good)
    refine ⟨π.symm i,?_⟩
    change (cleanRow E u (π (π.symm i))).height = k
    rw [Equiv.apply_symm_apply,cleanRow,if_pos ⟨l,e.symm ▸ good⟩]
    exact e
  · intro i j p e
    obtain ⟨l,_,f⟩ := clean_ok E u (π i) p
    obtain ⟨r,_,g⟩ := clean_ok E u (π j) (p.trans_eq e)
    have q := f.symm.trans (e.trans g)
    exact π.injective (le_antisymm (r _ q) (l _ q.symm))

theorem room (a : Plan) : a.K-1 ≤ bins a := by have := (capacity a).1; omega

def result (a : Plan) (hd : 0 < a.d) (D E : YoungDiagram) (A : ListAt a) (inc : ℕ)
    (P : Changes a) : ListAt a := out a hd D E A inc P ∘ Fin.castLE (room a)

include ha hp small endFit in
theorem result_ok (cap : Nat.sqrt (2*E.card) ≤ a.K-1) :
    Normal E (result a hd D E A inc P) :=
  (normal (inc := inc) hd ha hp small endFit).restrict (room a) cap

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
