import Fourier.ReadingCharacter

/-!
# A single chunk index for every dyadic band

Successive refills only change cells in the prescribed band. All
bands therefore have their chosen reading orders simultaneously,
without a separate action at the full band width. Any complete slab
in that order is a carrier inside this very same chunk tableau.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Finset Band
variable {n : ℕ} (A : Shape n) (d : ℕ → Orientation) (j : ℕ)

def first (j : ℕ) := 2^j - 1
def width (j : ℕ) := 2^j

theorem next : first (j+1) = first j + width j := by
  unfold first width
  have : 0 < 2^j := by positivity
  rw [pow_succ]
  omega

theorem first_mono : Monotone first :=
  monotone_nat_of_le_succ fun i => by rw [next]; omega

def block := slice .horizontal (first j) (width j) A.val
abbrev diagram := localShape .horizontal (first j) (width j) A
abbrev place := slot .horizontal (first j) (width j) A
abbrev raise := shift .horizontal (first j)

theorem offset_mono (s : Orientation) (D : YoungDiagram) : Monotone (offset s D) :=
  monotone_nat_of_le_succ fun i => by rw [offset_next];omega

theorem block_size :
    offset .horizontal A.val (first j) + (block A j).card =
      offset .horizontal A.val (first (j+1)) := by
  rw [next]
  exact slice_card _ _ _ _

theorem earlier_band {a b : ℕ} (lt : a < b) (i : Fin (block A a).card)
    (k : Fin (block A b).card) : place A a i < place A b k := by
  have le := offset_mono .horizontal A.val (first_mono (show a+1 ≤ b from lt))
  rw [← block_size] at le
  change offset .horizontal A.val (first a) + i.val < offset .horizontal A.val (first b) + k.val
  omega

def Spec (t : ℕ) (T : Tableau A) : Prop :=
  ∀ b (i : Fin (block A b).card), T.box (place A b i) =
    raise b ((seed (if b < t then d b else .horizontal) (diagram A b)).box i)

theorem initial : Spec A d 0 (seed .horizontal A) := by
  intro b i
  rw [if_neg (Nat.not_lt_zero _)]
  exact reference _ _ _ _ _

private def change (T : Tableau A) (e : Spec A d j T) : Band (diagram A j) A :=
  ofTranslate T (first j) 0 (offset := offset .horizontal A.val (first j))
    (slot := place A j) (fun _ => rfl)
    (covers_of_reference T _ _ (seed .horizontal (diagram A j)) (fun i => by
      have eq := e j i
      rw [if_neg (lt_irrefl _)] at eq
      exact eq))

private theorem step (T : Tableau A) (e : Spec A d j T) :
    Spec A d (j+1) ((change A d j T e).fill (seed (d j) (diagram A j))) := by
  intro b i
  by_cases eq : b = j
  · subst b
    rw [if_pos (Nat.lt_succ_self _)]
    exact ofTranslate_inside _ _ _ _ _ _ _
  · have outside : place A b i ∉ Set.range (place A j) := by
      rintro ⟨k,h⟩
      rcases lt_or_gt_of_ne eq with lt|lt
      · exact (earlier_band A lt i k).ne h.symm
      · exact (earlier_band A lt k i).ne h
    have h := e b i
    simp only [show b < j+1 ↔ b < j by omega]
    exact (ofTranslate_outside _ _ _ _ _ _ _ outside).trans h

def chunks : (t : ℕ) → {T : Tableau A // Spec A d t T}
  | 0 => ⟨_,initial A d⟩
  | t+1 => let u := chunks t
           ⟨_,step A d t u.val u.property⟩

def chunk (t : ℕ) : Tableau A := (chunks A d t).val

theorem chunk_box {t : ℕ} (lt : j < t) (i : Fin (block A j).card) :
    (chunk A d t).box (place A j i) = raise j ((seed (d j) (diagram A j)).box i) := by
  have e := (chunks A d t).property j i
  rw [if_pos lt] at e
  exact e

variable {t : ℕ} (lt : j < t) (lo h : ℕ)

abbrev slabShape := localShape (d j) lo h (diagram A j)

def slabSlot := place A j ∘ slot (d j) lo h (diagram A j)

def slabRow (d : ℕ → Orientation) (j lo : ℕ) := (cell (d j) lo 0).1 + first j
def slabCol (d : ℕ → Orientation) (j lo : ℕ) := (cell (d j) lo 0).2

def beginAt :=
  offset .horizontal A.val (first j) + offset (d j) (block A j) lo

theorem slab_pos (a : Fin (slice (d j) lo h (block A j)).card) :
    (slabSlot A d j lo h a).val = beginAt A d j lo + a.val :=
  (Nat.add_assoc _ _ _).symm

include lt in
theorem slab_box (a : Fin (slice (d j) lo h (block A j)).card) :
    (chunk A d t).box (slabSlot A d j lo h a) =
      translate (slabRow d j lo) (slabCol d j lo)
        ((seed (d j) (slabShape A d j lo h)).box a) := by
  rw [slabSlot,Function.comp_apply,chunk_box A d j lt,reference]
  simp [slabShape,raise,slabRow,slabCol,shift,translate,cell,add_assoc]

def slab (lt : j < t) : Band (slabShape A d j lo h) A :=
  ofTranslate (chunk A d t) (slabRow d j lo) (slabCol d j lo) (slab_pos A d j lo h)
    (covers_of_reference _ _ _ (seed (d j) (slabShape A d j lo h)) (slab_box A d j lt lo h))

theorem slab_reference :
    (slab A d j lo h lt).fill (seed (d j) (slabShape A d j lo h)) = chunk A d t :=
  ofTranslate_reference _ _ _ _ _ _ (slab_box A d j lt lo h)

theorem slab_change (c : Orientation) (i : ℕ)
    (p : Young.GroupN (length c (slabShape A d j lo h).val i)) (Y : Tableau A) :
    let C := slab A d j lo h lt
    let T := C.fill (seed c (slabShape A d j lo h))
    (Young.representation n).rep A (C.embed ((run c (slabShape A d j lo h) i).embed p)) Y T =
      if Y = T then c.character p else 0 :=
  filled_character c _ i _ p Y

end Fourier.Contents.Reading
