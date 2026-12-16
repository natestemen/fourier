import Fourier.SingletonRanks

/-!
# The local band conditions are exactly the tableau spectator conditions

The matched names determine the moved mask. Exterior geometric diagrams
are equivalent to the common second tableau and fixed boxes of the first
tableau outside the consecutive active interval.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Contents Young Strip Young.SignedInduction

variable {s : Orientation} {n j m t : ℕ} {μ : Shape m}

theorem common_prefix (P R : Tableau μ) (ht : t ≤ m)
    (same : (∀ i : Fin m, i.val < t → P.box i = R.box i) ∨
      (∀ i : Fin m, t ≤ i.val → P.box i = R.box i)) :
    path P t = path R t := by
  have cover (U V : Tableau μ) (e : ∀ i : Fin m, t ≤ i.val → U.box i = V.box i) :
      U.initial t ⊆ V.initial t := by
    rintro _ ⟨i,hi,rfl⟩
    obtain ⟨k,hk⟩ := (V.mem_iff _).mp ((U.mem_iff _).mpr ⟨i,rfl⟩)
    refine ⟨k,?_,hk⟩
    by_contra! ne
    have := U.box_injective ((e _ ne).trans hk)
    omega
  have he : P.initial t = R.initial t := by
    rcases same with h|h
    · ext c
      exact exists_congr (fun i => and_congr_right (fun hi => by rw [h i hi]))
    · exact Set.Subset.antisymm (cover P R h) (cover R P (fun i hi => (h i hi).symm))
  rw [take_initial P ht,take_initial R ht] at he
  rw [path_at P ht,path_at R ht]
  exact SetLike.coe_injective he

theorem tip_eq (X : State s n j) : (word X).1.val = X.shape j := by
  have h := col_path X (le_refl j)
  calc
    _ = path (word X).2.2 ((grid s).rank j) := (path_full _).symm
    _ = _ := (congrArg (path (word X).2.2) (rank_eq s j)).trans h

namespace RowBand
variable (B : RowBand s n j) (X Y : State s n j)
    {A : Shape ((grid s).rank j)} {P R Q : Tableau A}

theorem column_ext (ht : t ≤ j) : B.kernel.exterior t := Or.inl (show t ≤ n-B.b+j by omega)

theorem row_ext (ht : t ≤ n) : B.kernel.exterior (n-t+j) ↔ t ≤ B.a ∨ B.b ≤ t := by
  simp only [BandKernel.exterior,kernel]
  have := B.fit
  have := B.valid
  omega

theorem label_pair (h : B.kernel.Agree X Y) :
    ∃ (A : Shape ((grid s).rank j)) (P R Q : Tableau A),
      word X = ⟨A,P,Q⟩ ∧ word Y = ⟨A,R,Q⟩ := by
  have e : (word X).1 = (word Y).1 :=
    Subtype.ext ((tip_eq X).trans ((h.shape _ (B.column_ext le_rfl)).trans (tip_eq Y).symm))
  have box (i : Fin ((grid s).rank j)) : (word X).2.2.box i = (word Y).2.2.box i := by
    have hi := i.isLt.trans_eq (rank_eq s j)
    rw [← col_box X,← col_box Y,h.shape _ (B.column_ext hi.le),h.shape _ (B.column_ext hi)]
  generalize word X = l at e box ⊢
  generalize word Y = k at e box ⊢
  obtain ⟨A,P,Q⟩ := l
  obtain ⟨C,R,V⟩ := k
  change A = C at e
  subst C
  have eq : Q = V := Tableau.ext box
  subst V
  exact ⟨A,P,R,Q,rfl,rfl⟩

theorem mask_move (h : B.kernel.Agree X Y) :
    mask B.reach Y = Young.Cut.move B.p (mask B.reach X) := (moved_iff B.reach X Y).mp h.marks

theorem exterior_boxes (h : B.kernel.Agree X Y) (ex : word X = ⟨A,P,Q⟩)
    (ey : word Y = ⟨A,R,Q⟩) : Skew.Exterior (B.interval X) R P := by
  intro i hi
  let t := (Young.Cut.slot (mask B.reach X) i).val
  have ht : t < n := (Young.Cut.slot (mask B.reach X) i).isLt.trans_eq (total_rank s B.reach)
  have out : t < B.a ∨ B.b ≤ t := by
    rw [B.slot_range, B.in_band X i] at hi
    unfold t
    omega
  have fix := physical_rank B.reach B.support B.valid B.fit X
  have yes : (Young.Cut.slot (mask B.reach Y) i).val = t := by
    have hi' : i.val < rowCut X B.a ∨ rowCut X B.b ≤ i.val := by
      rw [B.slot_range] at hi
      omega
    have move := Young.Cut.move_active B.p (mask B.reach X) i
    rw [fix i hi',B.support _ out,← B.mask_move X Y h] at move
    exact congrArg Fin.val move
  have hx := row_box B.reach X i ht rfl
  have hy := row_box B.reach Y i ht yes
  change difference (X.shape (n-t+j)) (X.shape (n-(t+1)+j)) = _ at hx
  rw [ex,h.shape _ ((B.row_ext ht.le).mpr (by omega)),
    h.shape _ ((B.row_ext ht).mpr (by omega))] at hx
  rw [ey] at hy
  exact hy.symm.trans hx

theorem agreement_of_boxes (hm : mask B.reach Y = Young.Cut.move B.p (mask B.reach X))
    (ex : word X = ⟨A,P,Q⟩) (ey : word Y = ⟨A,R,Q⟩)
    (e : Skew.Exterior (B.interval X) R P) : B.kernel.Agree X Y := by
  refine ⟨(moved_iff B.reach X Y).mpr hm,?_⟩
  intro i hi
  by_cases hi' : i ≤ j
  · rw [← col_path X hi',← col_path Y hi',ex,ey]
  by_cases h : n+j ≤ i
  · rw [seam_empty X rfl i h,seam_empty Y rfl i h]
  let t := n+j-i
  have ht : t ≤ n := by unfold t;omega
  have eq : i = n-t+j := by unfold t;omega
  rw [eq] at hi ⊢
  have out := (B.row_ext ht).mp hi
  rw [← row_path X ht,← row_path Y ht,B.cuts_stable X Y hm ht out,ex,ey]
  apply common_prefix _ _ (show rowCut X t ≤ (grid s).rank j from (row_read X ht).choose)
  rcases out with l|r
  · left
    intro u hu
    have := rowCut_mono X l
    exact (e u (by rw [B.slot_range];omega)).symm
  · right
    intro u hu
    have := rowCut_mono X r
    exact (e u (by rw [B.slot_range];omega)).symm

end RowBand
end Fourier.RectangleSchedule.UnitGrid
