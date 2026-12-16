import Fourier.BandExtraction
import Fourier.StripCharacter
import Fourier.PieriSeed

/-!
# Actual row-reading and column-reading seeds

Rank cells in lexicographic order along either axis. The rank proof
also identifies the first label of every run, including empty runs,
with the number of cells on earlier lines.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Finset
variable {n : ℕ} {a b c : Cell} {D : YoungDiagram}

def line : Orientation → Cell → ℕ
  | .horizontal, x => x.1
  | .vertical, x => x.2

def withinLine : Orientation → Cell → ℕ
  | .horizontal, x => x.2
  | .vertical, x => x.1

variable (s : Orientation)

def Before (a b : Cell) : Prop :=
  line s a < line s b ∨ line s a = line s b ∧ withinLine s a < withinLine s b

theorem trans (ha : Before s a b) (hb : Before s b c) : Before s a c := by
  unfold Before at *
  omega

theorem total (h : a ≠ b) : Before s a b ∨ Before s b a := by
  cases s <;> simp only [Before,line,withinLine] <;>
    by_contra e <;> apply h <;> apply Prod.ext <;> omega

theorem extends_order (h : a < b) : Before s a b := by
  rw [lt_iff_le_not_ge, Prod.le_def,Prod.le_def] at h
  cases s <;> simp only [Before,line,withinLine] <;> omega

def rank (D : YoungDiagram) (a : Cell) := (D.cells.filter (fun b => Before s b a)).card

theorem less (ha : a ∈ D) : rank s D a < D.card := by
  refine card_lt_card ⟨filter_subset _ _,fun h => ?_⟩
  have e := (mem_filter.mp (h ha)).2
  simp [Before] at e

theorem strict (ha : a ∈ D) (h : Before s a b) : rank s D a < rank s D b := by
  apply card_lt_card
  constructor
  · exact fun t ht => mem_filter.mpr ⟨(mem_filter.mp ht).1,trans s (mem_filter.mp ht).2 h⟩
  · intro e
    have f := (mem_filter.mp (e (mem_filter.mpr ⟨ha,h⟩))).2
    simp [Before] at f

def labels (A : Shape n) : ↥A.val.cells ≃ Fin n := by
  let f : ↥A.val.cells → Fin n := fun x =>
    ⟨rank s A.val x.val,(less s x.property).trans_eq A.property⟩
  refine Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨?_,?_⟩)
  · intro x y h
    apply Subtype.ext
    have eq : rank s A.val x.val = rank s A.val y.val := congrArg Fin.val h
    by_contra ne
    rcases total s ne with e | e
    · exact (strict s x.property e).ne eq
    · exact (strict s y.property e).ne eq.symm
  · rw [Fintype.card_coe,Fintype.card_fin]
    exact A.property

def seed (A : Shape n) : Tableau A where
  val := (labels s A).symm
  property := by
    intro i j h
    have lt : labels s A ((labels s A).symm i) < labels s A ((labels s A).symm j) :=
      strict s ((labels s A).symm i).property (extends_order s h)
    simpa only [Equiv.apply_symm_apply] using lt

theorem seed_rank (A : Shape n) (i : Fin n) : rank s A.val ((seed s A).box i) = i.val :=
  congrArg Fin.val ((labels s A).apply_symm_apply i)

theorem box_rank (A : Shape n) {i : Fin n} (ha : a ∈ A.val)
    (h : rank s A.val a = i.val) : (seed s A).box i = a := by
  have e : labels s A ⟨a,ha⟩ = i := Fin.ext h
  exact congrArg Subtype.val ((congrArg (labels s A).symm e.symm).trans
    ((labels s A).symm_apply_apply _))

def offset (D : YoungDiagram) (i : ℕ) := (D.cells.filter (fun x => line s x < i)).card

def cell : Orientation → ℕ → ℕ → Cell
  | .horizontal, i, j => (i,j)
  | .vertical, i, j => (j,i)

@[simp] theorem line_cell (i j : ℕ) : line s (cell s i j) = i := by cases s <;> rfl
@[simp] theorem within_cell (i j : ℕ) : withinLine s (cell s i j) = j := by cases s <;> rfl
@[simp] theorem cell_eta (a : Cell) : cell s (line s a) (withinLine s a) = a := by cases s <;> rfl

def length : Orientation → YoungDiagram → ℕ → ℕ
  | .horizontal, μ => μ.rowLen
  | .vertical, μ => μ.colLen

theorem mem {i j : ℕ} : cell s i j ∈ D ↔ j < length s D i := by
  cases s
  · exact YoungDiagram.mem_iff_lt_colLen
  · exact YoungDiagram.mem_iff_lt_rowLen

theorem rank_cell {i j : ℕ} (h : j < length s D i) :
    rank s D (cell s i j) = offset s D i + j := by
  let U := D.cells.filter (fun x => line s x < i)
  let V := (range j).image (cell s i)
  have disj : Disjoint U V := by
    refine disjoint_left.mpr fun c hc he => ?_
    obtain ⟨a,_,rfl⟩ := mem_image.mp he
    simpa using (mem_filter.mp hc).2
  have eq : D.cells.filter (fun b => Before s b (cell s i j)) = U ∪ V := by
    ext x
    simp only [mem_filter,Before,line_cell,within_cell,U,V,mem_union,mem_image,mem_range]
    constructor
    · rintro ⟨hx,hx' | ⟨hi,hj⟩⟩
      · exact .inl ⟨hx,hx'⟩
      · exact .inr ⟨_,hj,hi ▸ cell_eta s x⟩
    · rintro (⟨ha,hb⟩ | ⟨b,hb,rfl⟩)
      · exact ⟨ha,.inl hb⟩
      · exact ⟨(mem s).mpr (hb.trans h),.inr ⟨line_cell _ _ _,by simpa using hb⟩⟩
  have inj : Function.Injective (cell s i) := by
    intro a b e
    simpa using congrArg (withinLine s) e
  rw [rank,eq,card_union_of_disjoint disj,show V.card = j by
    unfold V; rw [card_image_of_injective _ inj,card_range]]
  rfl

theorem offset_next (D : YoungDiagram) (i : ℕ) :
    offset s D (i+1) = offset s D i + length s D i := by
  have h : (D.cells.filter fun x => line s x = i).card = length s D i := by
    cases s
    · exact (YoungDiagram.colLen_eq_card D).symm
    · exact (YoungDiagram.rowLen_eq_card D).symm
  rw [← h,offset,offset,← card_union_of_disjoint (by
    exact disjoint_left.mpr fun a ha hb => ((mem_filter.mp ha).2).ne (mem_filter.mp hb).2)]
  apply congrArg Finset.card
  ext x
  simp only [mem_union,mem_filter,Nat.lt_succ_iff_lt_or_eq,and_or_left]

theorem offset_le (D : YoungDiagram) (i : ℕ) : offset s D i ≤ D.card :=
  card_le_card (filter_subset _ _)

theorem fits (A : Shape n) (i : ℕ) : offset s A.val i + length s A.val i ≤ n := by
  rw [← offset_next]
  exact (offset_le s A.val (i+1)).trans_eq A.property

def run (A : Shape n) (i : ℕ) := Young.StripSeed.band (offset s A.val i) n
    (length s A.val i) (fits s A i)

theorem run_box (A : Shape n) (i : ℕ) (j : Fin (length s A.val i)) :
    (seed s A).box ((run s A i).slot j) = cell s i j.val :=
  box_rank s A ((mem s).mpr j.isLt) (rank_cell s j.isLt)

theorem cover (A : Shape n) (k : Fin n) :
    ∃ i j, (run s A i).slot j = k := by
  let a := (seed s A).box k
  let i := line s a
  have ha : a ∈ A.val := ((seed s A).val k).property
  have h : withinLine s a < length s A.val i := (mem s).mp (by
    change cell s (line s a) _ ∈ A.val
    rwa [cell_eta])
  refine ⟨i,⟨_,h⟩,(seed s A).box_injective ?_⟩
  rw [run_box]
  exact cell_eta s a

end Fourier.Contents.Reading
