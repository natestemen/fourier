import Fourier.StaircaseSweepPairs

/-!
# Linear number of mixed cells in the constructed circuit

The executed list, including the two independently sorted partitions,
is in bijection with the finite set counted by the dyadic area argument.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Layout
open Contents Contents.Reading Strip Bands

variable {n b : ℕ} (D : Layout n b)

abbrev Event (b : ℕ) := Σ _ : Fin (slots b), Σ _ : Fin (slots b), Crossing ⊕ Crossing

def leftCode (t : D.Pair .horizontal) : Event b :=
  ⟨t.1.block,t.2.block,.inr ⟨t.1.band,t.2.band,t.2.lineNo,t.1.lineNo⟩⟩

def rightCode (t : D.Pair .vertical) : Event b :=
  ⟨t.1.block,t.2.block,.inl ⟨t.2.band,t.1.band,t.1.lineNo,t.2.lineNo⟩⟩

theorem left_inj : Function.Injective D.leftCode := by
  intro x y h
  simp [leftCode] at h
  exact Prod.ext (Address.ext h.1 h.2.2.1 h.2.2.2.2.2)
    (Address.ext h.2.1 h.2.2.2.1 h.2.2.2.2.1)

theorem right_inj : Function.Injective D.rightCode := by
  intro x y h
  simp [rightCode] at h
  exact Prod.ext (Address.ext h.1 h.2.2.2.1 h.2.2.2.2.1)
    (Address.ext h.2.1 h.2.2.1 h.2.2.2.2.2)

def events : List (Event b) :=
  (D.pairs .horizontal).map D.leftCode ++ (D.pairs .vertical).map D.rightCode

theorem events_nodup : D.events.Nodup := by
  rw [events,List.nodup_append']
  refine ⟨(D.pairs_distinct _).map D.left_inj,(D.pairs_distinct _).map D.right_inj,?_⟩
  intro z l r
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp l
  obtain ⟨y,_,e⟩ := List.mem_map.mp r
  simp [leftCode,rightCode] at e

def expected := gridEvents (D.shape false) (D.shape true)

theorem listed : D.events.toFinset = D.expected := by
  ext e
  rcases e with ⟨x,y,⟨k,j,u,v⟩ | ⟨j,k,v,u⟩⟩
  · simp only [List.mem_toFinset,events,List.mem_append,List.mem_map,expected,
      gridEvents,Finset.mem_sigma,Finset.mem_univ,true_and,crossings,
      Finset.inl_mem_disjSum,in_region,Nat.lt_succ_iff]
    constructor
    · rintro (⟨t,_,e⟩|⟨t,h,e⟩)
      · simp [leftCode] at e
      · simp [rightCode] at e
        obtain ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩ := e
        exact ⟨t.2.bounded,(D.pair_iff .vertical _).mp h,
          (row_nonempty _).mpr t.1.active,(col_nonempty _).mpr t.2.active⟩
    · rintro ⟨hk,hjk,hu,hv⟩
      let t : D.Pair .vertical :=
        (⟨x,j,u,hjk.trans_lt hk,(row_nonempty _).mp hu⟩,⟨y,k,v,hk,(col_nonempty _).mp hv⟩)
      exact Or.inr ⟨t,(D.pair_iff _ _).mpr hjk,rfl⟩
  · simp only [List.mem_toFinset,events,List.mem_append,List.mem_map,expected,
      gridEvents,Finset.mem_sigma,Finset.mem_univ,true_and,crossings,
      Finset.inr_mem_disjSum,in_region,Nat.add_zero]
    constructor
    · rintro (⟨t,h,e⟩|⟨t,_,e⟩)
      · simp [leftCode] at e
        obtain ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩ := e
        exact ⟨t.1.bounded,(D.pair_iff .horizontal _).mp h,
          (row_nonempty _).mpr t.2.active,(col_nonempty _).mpr t.1.active⟩
      · simp [rightCode] at e
    · rintro ⟨hj,hkj,hv,hu⟩
      let t : D.Pair .horizontal :=
        (⟨x,j,u,hj,(col_nonempty _).mp hu⟩,⟨y,k,v,hkj.trans hj,(row_nonempty _).mp hv⟩)
      exact Or.inl ⟨t,(D.pair_iff _ _).mpr hkj,rfl⟩

theorem exact_count : D.first.frames.length + D.last.frames.length = D.expected.card := by
  rw [← D.listed,List.toFinset_card_of_nodup D.events_nodup,events,List.length_append,
    List.length_map,List.length_map,length_pairs,length_pairs]
  rfl

theorem count : D.first.frames.length + D.last.frames.length ≤ 12 * (2*M + 1) * b := by
  rw [D.exact_count]
  exact grid_count _ _ D.big (fun _ => min_le_left _ _) (fun _ => min_le_left _ _)

end Fourier.Staircase.Sweep.Layout
