import Fourier.StaircaseEndBoundary

/-!
# One increment per active row

Counting boundary flags in physical traversal order gives the position
of a row in the sorted interval record. The same rank is obtained
independently at either boundary of a tied block.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip Young Young.StripSeed Finset LocalRows

variable {k : ℕ} {s : Orientation} {A B : YoungDiagram} {i j : Fin k}

def flags (V : Fin k → Cell) (left : Bool) := univ.filter (mark V left)
def count (V : Fin k → Cell) (left : Bool) (j : ℕ) :=
  #((flags V left).filter (fun i => i.val < j))

theorem flagged {V : Fin k → Cell} {left : Bool} :
    i ∈ flags V left ↔ mark V left i := by simp [flags]

theorem count_zero (V : Fin k → Cell) (left : Bool) : count V left 0 = 0 := by simp [count]

theorem count_full (V : Fin k → Cell) (left : Bool) : count V left k = #(flags V left) := by
  rw [count,filter_true_of_mem (fun i _ => i.isLt)]

theorem count_bound (V : Fin k → Cell) (left : Bool) (j : ℕ) : count V left j ≤ k := by
  simpa using card_le_univ ((flags V left).filter (fun i => i.val < j))

theorem count_succ (V : Fin k → Cell) (left : Bool) (i : Fin k) :
    count V left (i.val+1) = count V left i.val + if mark V left i then 1 else 0 := by
  unfold count
  by_cases h : mark V left i
  · have e : (flags V left).filter (fun j => j.val < i.val+1) =
        insert i ((flags V left).filter (fun j => j.val < i.val)) := by
      ext j
      simp only [mem_insert,mem_filter,flagged]
      constructor
      · rintro ⟨m,l⟩
        exact (eq_or_ne j i).imp_right (fun ne => ⟨m,by omega⟩)
      · rintro (rfl|⟨f,l⟩)
        · exact ⟨h,by omega⟩
        · exact ⟨f,by omega⟩
    rw [if_pos h,e,card_insert_of_notMem (by simp)]
  · have e : (flags V left).filter (fun j => j.val < i.val+1) =
        (flags V left).filter (fun j => j.val < i.val) := by
      apply filter_congr
      intro j hj
      have : i ≠ j := fun eq => h (eq.symm ▸ flagged.mp hj)
      omega
    rw [if_neg h,e,Nat.add_zero]

theorem count_le (V : Fin k → Cell) (left : Bool) {i j : ℕ} (h : i ≤ j) :
    count V left i ≤ count V left j :=
  card_le_card fun _ e => mem_filter.mpr ⟨(mem_filter.mp e).1,(mem_filter.mp e).2.trans_le h⟩

theorem extreme_exists {F : Finset Cell} {x : ℕ} (h : x ∈ names F) (high : Bool) :
    ∃ y ∈ F, y.1 = x ∧ extreme F high y := by
  obtain ⟨u,hu,rfl⟩ := mem_image.mp h
  let R := F.filter (fun y => y.1 = u.1)
  have hR : R.Nonempty := ⟨u,mem_filter.mpr ⟨hu,rfl⟩⟩
  cases high
  · obtain ⟨y,hy,le⟩ := exists_max_image R Prod.snd hR
    obtain ⟨m,e⟩ := mem_filter.mp hy
    exact ⟨y,m,e,fun z hz eq => not_lt.mpr (le z (mem_filter.mpr ⟨hz,eq.trans e⟩))⟩
  · obtain ⟨y,hy,le⟩ := exists_min_image R Prod.snd hR
    obtain ⟨m,e⟩ := mem_filter.mp hy
    exact ⟨y,m,e,fun z hz eq => not_lt.mpr (le z (mem_filter.mpr ⟨hz,eq.trans e⟩))⟩

def key (V : Fin k → Cell) (i : Fin k) := (point V i).1

variable (v : Valid s A B) (cap : #(B.cells \ A.cells) ≤ k) {high : Bool}
local notation "V" => array (k := k) s A B
local notation "F" => cells s A B

include v in
theorem unique {left : Bool} (hi : mark V left i) (hj : mark V left j)
    (lt : i < j) : key V i < key V j := by
  have h := order v lt hi.1 hj.1
  refine h.resolve_right fun e => ?_
  have bad := (same hi.1 hj.1).mp e.1
  cases left
  · exact (boundary v false hi.1).mp hi j lt bad.symm
  · exact (boundary v true hj.1).mp hj i lt bad

include v in
theorem distinct (left : Bool) : Set.InjOn (key V) ↑(flags V left) := by
  intro i hi j hj e
  rcases lt_trichotomy i j with lt|eq|gt
  · exact (ne_of_lt (unique v (flagged.mp hi) (flagged.mp hj) lt) e).elim
  · exact eq
  · exact (ne_of_lt (unique v (flagged.mp hj) (flagged.mp hi) gt) e.symm).elim

include v cap in
theorem image_keys (high : Bool) : (flags V (prev s high)).image (key V) = names F := by
  ext x
  constructor
  · rintro h
    obtain ⟨i,hi,rfl⟩ := mem_image.mp h
    exact mem_image_of_mem Prod.fst (contains (flagged.mp hi).1)
  · intro h
    obtain ⟨y,hy,rfl,he⟩ := extreme_exists h high
    obtain ⟨i,hi,rfl⟩ := covers cap hy
    exact mem_image.mpr ⟨i,flagged.mpr ((criterion v cap high hi).mpr he),rfl⟩

include v cap in
theorem total (high : Bool) : count V (prev s high) k = #(names F) := by
  rw [count_full,← image_keys v cap high,card_image_of_injOn (distinct v _)]

include v cap in
theorem rank (hi : mark V (prev s high) i) :
    count V (prev s high) i.val = #((names F).filter (· < key V i)) := by
  have e : (flags V (prev s high)).filter (fun j => j.val < i.val) = (flags V (prev s high)).filter (fun j => key V j < key V i) := by
    apply filter_congr
    intro j hj
    constructor
    · exact fun lt => unique v (flagged.mp hj) hi (show j < i from lt)
    · intro lt
      rcases lt_trichotomy i j with e|rfl|e
      · exact (not_lt.mpr (unique v hi (flagged.mp hj) e).le lt).elim
      · exact (lt_irrefl _ lt).elim
      · exact e
  rw [count,e,← image_keys v cap high,filter_image,
    card_image_of_injOn ((distinct v _).mono (filter_subset _ _))]

theorem ordinal {R : Finset ℕ} {x : ℕ} (hx : x ∈ R) :
    #((R).filter (· < x)) = ((R.orderIsoOfFin rfl).symm ⟨x,hx⟩).val := by
  let e := R.orderIsoOfFin rfl
  let i := e.symm ⟨x,hx⟩
  have eq : e i = ⟨x,hx⟩ := e.apply_symm_apply _
  rw [← Fin.card_Iio]
  symm
  refine card_bij (fun j _ => (e j).val) ?_ ?_ ?_
  · intro j hj
    have lt := e.strictMono (mem_Iio.mp hj)
    rw [eq] at lt
    exact mem_filter.mpr ⟨(e j).property,lt⟩
  · exact fun _ _ _ _ h => e.injective (Subtype.ext h)
  · intro y hy
    obtain ⟨mem,lt⟩ := mem_filter.mp hy
    refine ⟨e.symm ⟨y,mem⟩,mem_Iio.mpr ?_,congrArg Subtype.val (e.apply_symm_apply _)⟩
    exact e.symm.strictMono lt

include v cap in
theorem selected (hi : mark V (prev s high) i) (b : ℕ) :
    index F b (count V (prev s high) i.val) = key V i := by
  have mem : key V i ∈ names F := mem_image_of_mem Prod.fst (contains hi.1)
  rw [rank v cap hi,ordinal mem,index,dif_pos (Fin.isLt _),Fin.eta,OrderIso.apply_symm_apply]

end Fourier.Staircase.Profile.EdgeScan
