import Fourier.ReadingTableau

/-!
# Complete bands are translated straight diagrams

Cut out consecutive full rows or consecutive full columns, including
zero-width and truncated final bands. The local reading seed occupies
a consecutive interval in the ambient seed. This supplies the actual
slot, offset and covering proofs used in subgroup extraction.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Finset Band
variable {n : ℕ} {a b : Cell} {D : YoungDiagram}

def shift (s : Orientation) (lo : ℕ) :=
  translate (cell s lo 0).1 (cell s lo 0).2

variable (s : Orientation) (lo h : ℕ)

theorem shift_cell (i j : ℕ) :
    shift s lo (cell s i j) = cell s (i+lo) j := by
  cases s <;> rfl

theorem shift_line (a : Cell) : line s (shift s lo a) = line s a + lo := by
  cases s <;> rfl

theorem below_shift (a : Cell) : a ≤ shift s lo a := by
  cases s <;> simp [shift,Band.translate,cell,Prod.le_def]

def slice (D : YoungDiagram) : YoungDiagram where
  cells := D.cells.filter (fun a => line s a < h ∧ shift s lo a ∈ D)
  isLowerSet := by
    intro a b le hb
    obtain ⟨hb,hl,hs⟩ := mem_filter.mp hb
    refine mem_filter.mpr ⟨D.isLowerSet le hb,lt_of_le_of_lt ?_ hl,D.isLowerSet ?_ hs⟩
    · cases s
      · exact le.2
      · exact le.1
    · exact ⟨Nat.add_le_add_right le.1 _,Nat.add_le_add_right le.2 _⟩

theorem in_slice : a ∈ slice s lo h D ↔ line s a < h ∧ shift s lo a ∈ D := by
  change a ∈ D.cells.filter _ ↔ _
  rw [mem_filter]
  exact ⟨And.right,fun ha => ⟨D.isLowerSet (below_shift s lo a) ha.2,ha⟩⟩

theorem slice_length (D : YoungDiagram) {i : ℕ} (hi : i < h) :
    length s (slice s lo h D) i = length s D (lo+i) := by
  have ext (x y : ℕ) (e : ∀ j, j < x ↔ j < y) : x = y :=
    le_antisymm (le_of_not_gt fun a => lt_irrefl _ ((e y).mp a))
      (le_of_not_gt fun a => lt_irrefl _ ((e x).mpr a))
  apply ext
  intro j
  rw [← mem,← mem,in_slice,line_cell,shift_cell,add_comm i lo,and_iff_right hi]

theorem slice_offset (D : YoungDiagram) {i : ℕ} (hi : i ≤ h) :
    offset s D lo + offset s (slice s lo h D) i = offset s D (lo+i) := by
  induction i with
  | zero => simp [offset]
  | succ i ih =>
    rw [offset_next,← Nat.add_assoc,ih (by omega),slice_length s lo h D hi,
      ← offset_next, Nat.add_assoc]

theorem slice_card (D : YoungDiagram) :
    offset s D lo + (slice s lo h D).card = offset s D (lo+h) := by
  have e : offset s (slice s lo h D) h = (slice s lo h D).card := by
    exact congrArg Finset.card (filter_true_of_mem fun _ ha => ((in_slice s lo h).mp ha).1)
  rw [← e,slice_offset s lo h D le_rfl]

theorem slice_rank (ha : a ∈ slice s lo h D) :
    rank s D (shift s lo a) = offset s D lo + rank s (slice s lo h D) a := by
  obtain ⟨i,j,rfl⟩ : ∃ i j, a = cell s i j := ⟨_,_,(cell_eta s a).symm⟩
  have hi := ((in_slice s lo h).mp ha).1
  rw [line_cell] at hi
  have hj := (mem s).mp ha
  have hs := hj
  rw [slice_length s lo h D hi] at hs
  rw [shift_cell,add_comm i lo,rank_cell s hs,rank_cell s hj,← Nat.add_assoc,
    slice_offset s lo h D hi.le]

variable (A : Shape n)

def localShape := (⟨slice s lo h A.val,rfl⟩ : Shape (slice s lo h A.val).card)

def slot (i : Fin (slice s lo h A.val).card) : Fin n :=
  ⟨offset s A.val lo + i.val,(Nat.add_lt_add_left i.isLt _).trans_le
    ((slice_card s lo h A.val).trans_le ((offset_le s A.val _).trans_eq A.property))⟩

theorem reference (i : Fin (slice s lo h A.val).card) :
    (seed s A).box (slot s lo h A i) = shift s lo ((seed s (localShape s lo h A)).box i) := by
  have ha : (seed s (localShape s lo h A)).box i ∈ slice s lo h A.val :=
    ((seed s (localShape s lo h A)).val i).property
  apply box_rank s A ((in_slice s lo h).mp ha).2
  rw [slice_rank s lo h ha]
  exact congrArg (offset s A.val lo + ·) (seed_rank s (localShape s lo h A) i)

def band : Band (localShape s lo h A) A :=
  ofTranslate (seed s A) (cell s lo 0).1 (cell s lo 0).2
    (offset := offset s A.val lo) (slot := slot s lo h A) (fun _ => rfl)
    (covers_of_reference (seed s A) _ _ (seed s (localShape s lo h A)) (reference s lo h A))

theorem restore : (band s lo h A).fill (seed s (localShape s lo h A)) = seed s A :=
  ofTranslate_reference _ _ _ _ _ _ (reference s lo h A)

theorem inside (T : Tableau (localShape s lo h A)) (i : Fin (slice s lo h A.val).card) :
    ((band s lo h A).fill T).box (slot s lo h A i) = shift s lo (T.box i) :=
  ofTranslate_inside _ _ _ _ _ _ _

theorem outside (T : Tableau (localShape s lo h A)) (j : Fin n)
    (hj : j ∉ Set.range (slot s lo h A)) :
    ((band s lo h A).fill T).box j = (seed s A).box j :=
  ofTranslate_outside _ _ _ _ _ _ _ hj

end Fourier.Contents.Reading
