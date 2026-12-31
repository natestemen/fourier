import Fourier.StaircaseCauchyRunMerge

/-!
# Correctness of the descending common refinement

A strict decrease from u to l creates the interval [l,u). Repeated
keys create empty slots. At every row of a nonempty interval, the
packed running sum is exactly the two row lengths at that row.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room extend endQuery)
open Finset DiagramWindow

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}

abbrev Perm (a : Plan) := Equiv.Perm (Room a)

def lower (a : Plan) (i : Fin (2*a.K)) : Room a := ⟨i.val+1,by have := extent a; omega⟩

def line (N : ℕ) (A B : ListAt a) (π : Perm a) (j : Room a) :=
  tall N A B (which a (π j))

def cumulative (A B : ListAt a) (π : Perm a) (i : Fin (2*a.K)) :=
  ∑ j : Room a, if j.val < i.val+1 then pay A B (which a (π j)) else 0

def table (N : ℕ) (A B : ListAt a) (π : Perm a) (i : Fin (2*a.K)) :=
  let u := line N A B π (extend a i)
  let l := line N A B π (lower a i)
  let v := cumulative A B π i
  if l < u then Tile.mk l u (v % 2^a.d) (v / 2^a.d) else empty

variable (ha : Describes a R A) (hb : Describes a S B) {π : Perm a}
    (ordered : Antitone (line (R.card+S.card) A B π))

theorem end_zero {N : ℕ} (π : Perm a) (A B : ListAt a) (ord : Antitone (line N A B π)) :
    line N A B π (endQuery a) = 0 := by
  by_contra! nz
  have early (i : Fin (2*a.K+1)) :
      (π (i.castLE (extent a))).val < 2*a.K := by
    let j : Room a := i.castLE (extent a)
    have ij : j ≤ endQuery a := Nat.le_of_lt_succ i.isLt
    have e := ord ij
    by_contra! late
    have b : which a (π j).val = .blank := by
      change 2*a.K ≤ (π j).val at late
      unfold which
      have := a.positive
      rw [dif_neg (by omega),dif_neg (by omega),if_neg (by omega)]
    rw [line,line,b] at e
    exact nz (Nat.eq_zero_of_le_zero e)
  let f : Fin (2*a.K+1) → Fin (2*a.K) :=
    fun i => ⟨_,early i⟩
  have inj : Function.Injective f := by
    intro i j e
    have eq : π (i.castLE (extent a)) = π (j.castLE (extent a)) :=
      Fin.ext (congrArg (@Fin.val (2*a.K)) e)
    exact Fin.ext (congrArg (@Fin.val (2^Shared.height a)) (π.injective eq))
  have t := Fintype.card_le_of_injective f inj
  simp at t

theorem unique_interval {N : ℕ} (A B : ListAt a) (π : Perm a)
    (ord : Antitone (line N A B π)) (j : ℕ) (lt : j < N) :
    ∃! i : Fin (2*a.K), line N A B π (lower a i) ≤ j ∧ j < line N A B π (extend a i) := by
  let u := line N A B π
  let F := univ.filter (fun i => j < u i)
  have ne : F.Nonempty := by
    obtain ⟨k,hk⟩ := stop_slot a
    exact ⟨π.symm k,mem_filter.mpr ⟨mem_univ _,by simpa [u,line,hk,tall] using lt⟩⟩
  let z := F.max' ne
  have top : j < u z := (mem_filter.mp (max'_mem F ne)).2
  have bound : z.val < 2*a.K := by
    by_contra! bad
    have e := ord (show endQuery a ≤ z from bad)
    rw [end_zero π A B ord] at e
    exact (Nat.not_lt_zero j) (top.trans_le e)
  let i : Fin (2*a.K) := ⟨_,bound⟩
  have lo : u (lower a i) ≤ j := by
    by_contra! gt
    have e : lower a i ≤ z := le_max' F (lower a i) (mem_filter.mpr ⟨mem_univ _,gt⟩)
    exact (Nat.not_succ_le_self z.val) e
  refine ⟨i,⟨lo,top⟩,?_⟩
  rintro t ⟨l,h⟩
  apply le_antisymm
  · exact le_max' F (extend a t) (mem_filter.mpr ⟨mem_univ _,h⟩)
  · by_contra! e
    exact top.not_ge ((ord (show lower a t ≤ z from e)).trans l)

include ha hb ordered in
theorem at_interval (i : Fin (2*a.K)) (j : ℕ)
    (lo : line (R.card+S.card) A B π (lower a i) ≤ j)
    (hi : j < line (R.card+S.card) A B π (extend a i)) :
    cumulative A B π i = R.rowLen j + 2^a.d * S.rowLen j := by
  rw [← packed ha hb,← Equiv.sum_comp π]
  refine sum_congr rfl fun k _ => ?_
  by_cases e : k.val < i.val+1
  · have h := hi.trans_le (ordered (show k ≤ extend a i from Nat.le_of_lt_succ e))
    unfold line at h
    rw [if_pos e,if_pos h]
  · have l := (ordered (show lower a i ≤ k from not_lt.mp e)).trans lo
    unfold line at l
    rw [if_neg e,if_neg l.not_gt]

theorem member (N : ℕ) (A B : ListAt a) (π : Perm a) (i : Fin (2*a.K)) (j : ℕ) :
    In (table N A B π i) j ↔
    line N A B π (lower a i) ≤ j ∧ j < line N A B π (extend a i) := by
  unfold table
  dsimp only
  split
  · rfl
  · simp [In,empty]; omega

include ha hb ordered in
theorem valid {o : ℕ} (fit : Fits R S a.d o) : Covers R S (table (R.card+S.card) A B π) where
  legal i := by
    unfold table
    dsimp only
    split
    · next h => exact Or.inr ⟨h,(bounds ha hb _).1⟩
    · exact Or.inl rfl
  rows i j h := by
    obtain ⟨l,r⟩ := (member _ _ _ _ _ _).mp h
    have le : R.rowLen j < 2^a.d := by
      have := row_bound R j
      have := fit.1
      have := fit.2
      omega
    simp only [table,if_pos (l.trans_lt r),at_interval ha hb ordered i j l r,
      Nat.add_mul_mod_self_left,Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.mod_eq_of_lt le,Nat.div_eq_of_lt le,zero_add,and_self]
  cover j hj := by
    simp only [member]
    exact unique_interval _ _ _ ordered _ hj

end Runs
end Cuts
end Fourier.Staircase.Cauchy
