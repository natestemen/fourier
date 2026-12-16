import Fourier.PanelSpan

/-!
# Cumulative run lengths after routing

Recover the destination cuts from public capacities, without assuming
existence of a single valid destination shape chain.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv RectangleSchedule RectangleSchedule.Edge
variable {n m r : ℕ}

theorem prior_ordered {f : Fin n → Fin m} (inc : Monotone f) (t : ℕ) (i : Fin n) :
    i.val < prior f t ↔ (f i).val < t := by
  constructor
  · intro lo
    by_contra! hi
    have sub : univ.filter (fun j => (f j).val < t) ⊆ Iio i := by
      intro j hj
      exact mem_Iio.mpr (lt_of_not_ge fun le =>
        (not_le.mpr (mem_filter.mp hj).2) (hi.trans (inc le)))
    exact lo.not_ge ((card_le_card sub).trans_eq (Fin.card_Iio i))
  · intro lt
    have sub : Iic i ⊆ univ.filter (fun j => (f j).val < t) :=
      fun j hj => mem_filter.mpr ⟨mem_univ _,lt_of_le_of_lt (inc (mem_Iic.mp hj)) lt⟩
    exact (Fin.card_Iic i).symm.le.trans (card_le_card sub)

theorem prior_step (f : Fin n → Fin m) (i : Fin m) :
    prior f (i.val+1) = prior f i.val + (run f i).card := by
  let s := univ.filter (fun j => (f j).val < i.val)
  have eq : univ.filter (fun j => (f j).val < i.val+1) = s ∪ run f i := by
    ext t
    simp only [s,mem_union,mem_filter,mem_univ,true_and,mem_run,Fin.ext_iff]
    omega
  have sep : Disjoint s (run f i) := by
    refine disjoint_left.mpr ?_
    intro t ht hu
    exact (mem_filter.mp ht).2.ne (congrArg Fin.val ((mem_run _ _ _).mp hu))
  rw [prior,eq,card_union_of_disjoint sep]
  rfl

namespace Series
variable (X : Series n r) (Z : Plan r)

theorem routed_size (a : Fin (X.cut 0 + r)) :
    (run (X.transported Z) ((X.order Z).names a)).card = (run X.labels a).card := by
  have slots : run (X.transported Z) ((X.order Z).names a) =
      (run X.labels a).image (X.physical Z).perm := (X.order Z).slots a
  rw [slots,card_image_of_injective _ (X.physical Z).perm.injective]

theorem routed_old (i : ℕ) (hi : i ≤ X.cut 0) : prior (X.transported Z) i = i := by
  induction i with
  | zero => simp [prior]
  | succ i ih =>
    let a : Fin (X.cut 0) := ⟨i,hi⟩
    have eq := X.routed_size Z (a.castAdd r)
    rw [X.names_prefix,X.singleton] at eq
    exact (prior_step _ (a.castAdd r)).trans (congrArg₂ (· + ·) (ih (by omega)) eq)

variable (g : Geometry) (base : X.D 0 = g.right)
    (lengths : ∀ i : Fin r, g.capacity (row (Z.perm i).val) = X.amount i.val)

include base lengths in
theorem routed_prior (j : ℕ) (hj : j ≤ r) :
    prior (X.transported Z) (X.cut 0 + j) = rowRank g j := by
  induction j with
  | zero =>
    rw [Nat.add_zero,X.routed_old _ _ le_rfl,rowRank,cut,base]
  | succ j ih =>
    let t : Fin r := ⟨j,hj⟩
    obtain ⟨i,hi⟩ := Z.perm.surjective t
    have eq := X.routed_size Z (i.natAdd (X.cut 0))
    rw [X.names_run,X.run_size,← lengths,hi] at eq
    rw [rowRank]
    exact (prior_step _ (t.natAdd (X.cut 0))).trans (congrArg₂ (· + ·) (ih (by omega)) eq)

include base lengths in
theorem routed_last : n = rowRank g r := by
  rw [← X.routed_prior Z g base lengths r le_rfl]
  have eq : univ.filter (fun t => (X.transported Z t).val < X.cut 0 + r) = univ :=
    filter_true_of_mem fun t _ => (X.transported Z t).isLt
  rw [prior,eq,card_univ,Fintype.card_fin]

include base lengths in
theorem routed_mem (j : Fin r) (t : Fin n) :
    t ∈ run (X.transported Z) (j.natAdd (X.cut 0)) ↔
      rowRank g j.val ≤ t.val ∧ t.val < rowRank g (j.val+1) := by
  rw [← X.routed_prior Z g base lengths _ j.isLt.le,
    ← X.routed_prior Z g base lengths _ j.isLt,← not_lt,
    prior_ordered (X.ordered_output Z),prior_ordered (X.ordered_output Z),
    mem_run,Fin.ext_iff,Fin.val_natAdd]
  omega

end Series
end Fourier.Young.Cut.Panel
