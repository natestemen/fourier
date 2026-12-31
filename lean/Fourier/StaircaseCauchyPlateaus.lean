import Fourier.StaircaseCauchyTiles

/-!
# Existence of a short plateau list

Take the common refinement of the two diagrams' row runs. At most
one record is needed per strict drop of either diagram, plus the
initial interval. Unused records are set to the zero sentinel.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cauchy.Cuts
open DiagramWindow Finset Port.Tail
namespace Partition

def drops (D : YoungDiagram) (n : ℕ) :=
  ((range n).filter fun j => D.rowLen (j+1) < D.rowLen j).image Nat.succ

theorem drops_count (D : YoungDiagram) (n : ℕ) :
    (drops D n).card ≤ Nat.sqrt (2*D.card) :=
  card_image_le.trans (Ribbon.staircase D _ (fun _ h => (mem_filter.mp h).2))

variable (R S : YoungDiagram)

def points :=
  let n := R.card+S.card
  (insert 0 (drops R n ∪ drops S n)).filter (· < n)

theorem count : (points R S).card ≤ 1 + Nat.sqrt (2*R.card) + Nat.sqrt (2*S.card) := by
  let n := R.card+S.card
  have h := ((card_filter_le (insert 0 (drops R n ∪ drops S n)) (· < n)).trans
    (card_insert_le _ _))
  change (points R S).card ≤ _ at h
  have u := (card_union_le (drops R n) (drops S n)).trans
    (Nat.add_le_add (drops_count R n) (drops_count S n))
  omega

abbrev Idx := ↥(points R S)

theorem inside (i : Idx R S) : i.val < R.card+S.card := (mem_filter.mp i.property).2

def beyond (i : Idx R S) := (insert (R.card+S.card) (points R S)).filter (i.val < ·)

theorem beyond_end (i : Idx R S) : R.card+S.card ∈ beyond R S i :=
  mem_filter.mpr ⟨mem_insert_self _ _,inside R S i⟩

def stop (i : Idx R S) := (beyond R S i).min' ⟨_,beyond_end R S i⟩

theorem stop_mem (i : Idx R S) : stop R S i ∈ beyond R S i := min'_mem _ _

theorem stop_bounds (i : Idx R S) :
    i.val < stop R S i ∧ stop R S i ≤ R.card + S.card :=
  ⟨(mem_filter.mp (stop_mem R S i)).2,min'_le _ _ (beyond_end R S i)⟩

theorem maximal (i : Idx R S) (j : ℕ) (lt : j < stop R S i) :
    ∀ k ∈ points R S, k ≤ j → k ≤ i.val := by
  intro k hk le
  by_contra! gt
  exact (not_lt_of_ge ((min'_le _ k (show k ∈ beyond R S i from
    mem_filter.mpr ⟨mem_insert_of_mem hk,gt⟩)).trans le)) lt

def chunk (i : Idx R S) : Tile := ⟨i.val,stop R S i,R.rowLen i.val,S.rowLen i.val⟩

theorem same (i : Idx R S) (j : ℕ) (lo : i.val ≤ j) (hi : j < stop R S i) :
    R.rowLen j = R.rowLen i.val ∧ S.rowLen j = S.rowLen i.val := by
  induction j,lo using Nat.le_induction with
  | base => exact ⟨rfl,rfl⟩
  | succ j hj ih =>
    have bd := hi.trans_le (stop_bounds R S i).2
    have h : j+1 ∉ points R S := fun e => by
      have := maximal R S i _ hi _ e le_rfl
      omega
    have flat (D : YoungDiagram)
        (sub : drops D (R.card+S.card) ⊆ drops R (R.card+S.card) ∪ drops S (R.card+S.card)) :
        D.rowLen (j+1) = D.rowLen j := by
      refine le_antisymm (D.rowLen_anti _ _ (by omega)) (le_of_not_gt ?_)
      intro drop
      exact h (mem_filter.mpr ⟨mem_insert_of_mem (sub (mem_image.mpr
        ⟨j,mem_filter.mpr ⟨mem_range.mpr (by omega),drop⟩,rfl⟩)),bd⟩)
    rw [flat R subset_union_left,flat S subset_union_right]
    exact ih (by omega)

theorem partition (j : ℕ) (hj : j < R.card+S.card) : ∃! i, In (chunk R S i) j := by
  let F := (points R S).filter (· ≤ j)
  have first : 0 ∈ F := by simp [F,points,show 0 < R.card+S.card by omega]
  let b := F.max' ⟨_,first⟩
  obtain ⟨hb,le⟩ := mem_filter.mp (show b ∈ F from max'_mem _ _)
  let i : Idx R S := ⟨b,hb⟩
  have hi : j < stop R S i := by
    by_contra! e
    have hp : stop R S i ∈ points R S := (mem_insert.mp
      (mem_filter.mp (stop_mem R S i)).1).resolve_left (by omega)
    have he : stop R S i ≤ b := le_max' _ _ (mem_filter.mpr ⟨hp,e⟩)
    exact (not_le_of_gt (stop_bounds R S i).1) he
  refine ⟨i,⟨le,hi⟩,fun t h => Subtype.ext ?_⟩
  exact le_antisymm (maximal R S i j hi t.val t.property h.1)
    (maximal R S t j h.2 i.val i.property le)

variable {m : ℕ} (e : Idx R S ↪ Fin m)

def array (j : Fin m) : Tile :=
  if h : ∃ i, e i = j then chunk R S h.choose else empty

theorem at_index (i : Idx R S) : array R S e (e i) = chunk R S i := by
  have h : ∃ t, e t = e i := ⟨i,rfl⟩
  rw [array,dif_pos h,e.injective h.choose_spec]

theorem complete : Covers R S (array R S e) where
  legal j := by
    rw [array]
    split
    · exact Or.inr (stop_bounds R S _)
    · exact Or.inl rfl
  rows j t h := by
    rw [array] at h ⊢
    split
    · next p =>
      rw [dif_pos p] at h
      exact same R S _ _ h.1 h.2
    · next p =>
      rw [dif_neg p] at h
      simp [In,empty] at h
  cover j hj := by
    obtain ⟨i,hi,eq⟩ := partition R S j hj
    refine ⟨e i,by simpa only [at_index] using hi,?_⟩
    intro t ht
    by_cases h : ∃ k, e k = t
    · obtain ⟨k,rfl⟩ := h
      rw [at_index] at ht
      rw [eq k ht]
    · simp [array,h,In,empty] at ht

end Partition

theorem short {R S : YoungDiagram} {m : ℕ}
    (le : 1 + Nat.sqrt (2*R.card) + Nat.sqrt (2*S.card) ≤ m) :
    ∃ T : Fin m → Tile, Covers R S T := by
  have capacity : Fintype.card (Partition.Idx R S) ≤ Fintype.card (Fin m) := by
    rw [Fintype.card_fin,Fintype.card_coe]
    exact (Partition.count R S).trans le
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le capacity
  exact ⟨_, Partition.complete R S e⟩

theorem short_grid {R S : YoungDiagram} {b : ℕ} (hr : R.card ≤ b) (hs : S.card ≤ b) :
    ∃ T : Fin (2*(Nat.sqrt (2*b)+1)) → Tile, Covers R S T := by
  apply short
  have := Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 hr)
  have := Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 hs)
  omega

end Fourier.Staircase.Cauchy.Cuts
