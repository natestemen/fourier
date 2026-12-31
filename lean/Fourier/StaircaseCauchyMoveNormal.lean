import Fourier.StaircaseCauchyMovePack

/-!
# Canonical cache order and truncation

A positive height occurs exactly once and has strictly positive
multiplicity. Every unused record is zero. This order makes a
forward update followed by the opposite update bitwise reversible.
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

structure Normal {m : ℕ} (E : YoungDiagram) (B : Fin m → Run) : Prop where
  sorted : Antitone (fun i => (B i).height)
  widths : ∀ i, (B i).width = drop E (B i).height
  sound : ∀ i, 0 < (B i).height → Survives E (B i).height
  find : ∀ k, Survives E k → ∃ i, (B i).height = k
  once : ∀ i j, 0 < (B i).height → (B i).height = (B j).height → i = j

theorem supported (E : YoungDiagram) (k : ℕ) :
    Survives E k ↔ 0 < k ∧ k-1 ∈ Disclosure.drops E := by
  cases k with
  | zero => simp [Survives]
  | succ j =>
    simp only [Survives,drop,Nat.add_sub_cancel,Disclosure.drops,mem_filter,mem_range,
      Nat.sub_pos_iff_lt,Nat.succ_pos,true_and]
    exact ⟨fun h => ⟨(Contents.Shape.cell_bounds (⟨E,rfl⟩ : Contents.Shape E.card)
      (i := j) (j := 0) (YoungDiagram.mem_iff_lt_rowLen.mpr
        ((Nat.zero_le _).trans_lt h))).1,h⟩,And.right⟩

namespace Normal
variable {m : ℕ} {D : YoungDiagram} {B C : Fin m → Run} (h : Normal D B)

include h in
theorem short (i : Fin m) (pos : 0 < (B i).height) :
    i.val < Nat.sqrt (2*D.card) := by
  let c (j : Fin (i.val+1)) := j.castLE i.isLt
  have p (j : Fin (i.val+1)) : 0 < (B (c j)).height :=
    pos.trans_le (h.sorted (show c j ≤ i from Nat.le_of_lt_succ j.isLt))
  let f (j : Fin (i.val+1)) : ↥(Disclosure.drops D) :=
    ⟨_,((supported D _).mp (h.sound _ (p j))).2⟩
  have inj : Function.Injective f := by
    intro j k e
    have u : (B (c j)).height - 1 = (B (c k)).height - 1 := congrArg Subtype.val e
    have same := h.once (c j) (c k) (p j) (by have := p j; have := p k; omega)
    exact Fin.ext (congrArg (@Fin.val m) same)
  have le := Fintype.card_le_of_injective f inj
  rw [Fintype.card_fin,Fintype.card_coe] at le
  exact le.trans (Ribbon.staircase D _ fun _ q => (mem_filter.mp q).2)

include h in
theorem restrict {q : ℕ} (le : q ≤ m) (cap : Nat.sqrt (2*D.card) ≤ q) :
    Normal D (B ∘ Fin.castLE le) where
  sorted := fun i j t => h.sorted (show i.castLE le ≤ j.castLE le from t)
  widths _ := h.widths _
  sound _ := h.sound _
  find k u := by
    obtain ⟨i,e⟩ := h.find k u
    have pos : 0 < (B i).height := e.symm ▸ u.1
    exact ⟨⟨i.val,(h.short i pos).trans_le cap⟩,e⟩
  once i j p e := Fin.ext (congrArg (@Fin.val m) (h.once _ _ p e))

include h in
theorem unique (g : Normal D C) : B = C := by
  have compare (i : Fin m) (ih : ∀ j < i, (B j).height = (C j).height) :
      (B i).height ≤ (C i).height := by
    by_contra! bad
    have pos := (Nat.zero_le _).trans_lt bad
    obtain ⟨j,e⟩ := g.find _ (h.sound i pos)
    rcases lt_or_ge j i with l|l
    · exact l.ne (h.once _ _ pos ((ih j l).trans e).symm).symm
    · exact bad.not_ge (e.symm.trans_le (g.sorted l))
  have eq (i : Fin m) : (B i).height = (C i).height := by
    induction i using WellFoundedLT.induction with
    | ind i ih =>
      apply le_antisymm (compare i ih)
      by_contra! bad
      have pos := (Nat.zero_le _).trans_lt bad
      obtain ⟨j,e⟩ := h.find _ (g.sound i pos)
      rcases lt_or_ge j i with l|l
      · exact l.ne (g.once _ _ pos (e.symm.trans (ih j l))).symm
      · exact bad.not_ge (e.symm.trans_le (h.sorted l))
  funext i
  obtain ⟨u,v⟩ := show (B i).height = (C i).height ∧ (B i).width = (C i).width from
    ⟨eq i,by rw [h.widths,g.widths,eq]⟩
  cases e : B i
  cases f : C i
  simp_all only

include h in
theorem describes {a : Plan} (len : m = a.K-1) :
    Describes a D (fun i => B (Fin.cast len.symm i)) := by
  subst m
  have small (i) : (B i).height ≤ D.card := by
    by_cases p : 0 < (B i).height
    · have := mem_range.mp (mem_filter.mp ((supported D _).mp (h.sound _ p)).2).1
      omega
    · omega
  constructor
  · intro i
    exact ⟨small i,(h.widths i).trans_le ((Nat.sub_le _ _).trans (row_bound D _))⟩
  intro j
  have live (u : ↥(Disclosure.drops D)) : ∃ i, (B i).height = u.val+1 :=
    h.find _ ((supported D _).mpr ⟨Nat.succ_pos _,by simp⟩)
  choose f hf using live
  have inj : Function.Injective f := by
    intro i k e
    exact Subtype.ext (Nat.succ.inj ((hf i).symm.trans (by rw [e,hf])))
  rw [Disclosure.telescoping,← sum_attach]
  refine Fintype.sum_of_injective f inj _ _ ?_ ?_
  · intro i off
    have z : ¬ 0 < (B i).height := by
      intro p
      let t : ↥(Disclosure.drops D) := ⟨_,((supported D _).mp (h.sound _ p)).2⟩
      apply off
      refine ⟨t,(h.once i (f t) p ?_).symm⟩
      rw [hf]
      exact (Nat.sub_add_cancel p).symm
    simp [Nat.eq_zero_of_not_pos z]
  · intro i
    simp [h.widths,hf,drop]

end Normal
end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
