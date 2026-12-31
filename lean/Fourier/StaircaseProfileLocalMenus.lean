import Fourier.StaircaseProfileBill
import Fourier.StaircaseProfileLocalBoxes

/-!
# Local row and column reads at the valley and peak

The two endpoint traversals use different public offsets. Every reader
can use just the local coordinates of the edge in question. The proofs
below pass these data through the stock construction to the menu API.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.LocalRows
open CliffordT Sweep Strip Finset YoungDiagram
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound

variable {N p t b m n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation)

abbrev atEnd := finalPath (W.runs A d false) (W.runs A d true)

def address (c : Bool) (i : Fin (W.runs A d c)) : Fin (atEnd W A d).length :=
  ⟨if c then i.val else W.runs A d false - (i.val+1) + W.runs A d true,by
    cases c <;> simp [atEnd,finalPath,RectangleSchedule.rows,cols] <;> omega⟩

variable (fit : n ≤ b) (large : b ≤ 2*N)

include fit in
theorem room : Store.count (W.bundle Y A d) (atEnd W A d) ≤ 2*b :=
  Store.count_bound (Slice.Place.end_ready _ _) ((W.packed_le Y A d).trans fit)
    (W.bundle_balance Y A d)

def mode (c : Bool) (i : ℕ) :=
  (W.bundle Y A d).sign (if c then .col i else .row i)

variable (L : Menus W A d N p t b m) (tag : Bits m)

theorem incoming (x : W.Packed Y A d)
    (ok : ∀ c i (hi : i < W.runs A d c), reads (L c i hi) tag (mode W Y A d c i)
      (recover (Factor.bound W Y A d fit) (Factor.port W A d c ⟨i,hi⟩)
        (Store.code b (bitReserve b) x))) :
    L.Incoming fit large (Y := Y) x tag := by
  have bound := (W.packed_le Y A d).trans fit
  constructor
  · apply records
    intro i hi
    have e := ok true i hi
    rw [recover_eq _ _ (ready_initial _ _) bound x] at e
    have h := cells_subset_iff.mpr ((W.old_cols Y A d fit x).valid i hi).le
    change reads _ _ _ ((chain x i).cells ∆ (chain x (i+1)).cells) at e
    rw [symmDiff_of_le h] at e
    exact e
  · apply records
    intro i hi
    have e := ok false i hi
    rw [recover_eq _ _ (ready_initial _ _) bound x] at e
    let r := W.runs A d false
    have eq : r-(i+1)+1 = r-i := by unfold r; omega
    have h := cells_subset_iff.mpr ((W.old_rows Y A d fit x).valid i hi).le
    change reads _ _ _ ((x.shape (r-(i+1))).cells ∆ (x.shape (r-(i+1)+1)).cells) at e
    erw [eq,symmDiff_comm,symmDiff_of_le h] at e
    exact e

theorem outgoing (x : W.Crossed Y A d)
    (ok : ∀ c i (hi : i < W.runs A d c), reads (L c i hi) tag (mode W Y A d c i)
      (recover (room W Y A d fit) (address W A d c ⟨i,hi⟩)
        (Store.code b (bitReserve b) x))) :
    L.Outgoing fit large (Y := Y) x tag := by
  have bound := (W.packed_le Y A d).trans fit
  constructor
  · apply records
    intro i hi
    have e := ok true i hi
    rw [recover_eq _ _ (Slice.Place.end_ready _ _) bound x] at e
    have h := cells_subset_iff.mpr ((W.new_cols Y A d fit x).valid i hi).le
    change reads _ _ _ ((x.shape i).cells ∆ (x.shape (i+1)).cells) at e
    rw [symmDiff_of_le h] at e
    exact e
  · apply records
    intro i hi
    have e := ok false i hi
    rw [recover_eq _ _ (Slice.Place.end_ready _ _) bound x] at e
    let r := W.runs A d false
    let q := W.runs A d true
    have eq : r-(i+1)+q+1 = r-i+q := by unfold r; omega
    have h := cells_subset_iff.mpr ((W.new_rows Y A d fit x).valid i hi).le
    change reads _ _ _ ((x.shape (r-(i+1)+q)).cells ∆ (x.shape (r-(i+1)+q+1)).cells) at e
    erw [eq,symmDiff_comm,symmDiff_of_le h] at e
    exact e


theorem address_bound (c : Bool) (i : Fin (W.runs A d c)) :
    (W.bundle Y A d).capacity ((atEnd W A d).get (address W A d c i)) ≤ W.reserved A d c i.val := by
  let r := W.runs A d false
  let q := W.runs A d true
  have hit : (atEnd W A d).get (address W A d c i) = if c then .col i.val else .row i.val := by
    apply Option.some.inj
    rw [List.get_eq_getElem,← List.getElem?_eq_getElem]
    cases c
    · have e := seam_row q q i.isLt
      rw [show seam r q q = finalPath r q by simp [RectangleSchedule.seam,finalPath]] at e
      exact e
    · change (finalPath r q)[i.val]? = some (.col i.val)
      rw [finalPath,List.getElem?_append_left (by simp [cols,q,i.isLt])]
      simp [cols,q,i.isLt]
  rw [hit]
  cases c <;> exact W.degree_bound Y A d _ _

/-- A single arithmetic task for both endpoint circuits. It is given
the addresses of a list of padded coordinate pairs, and need only
extract and group the nonempty rows after orienting the coordinates.
The parameter `limit` bounds public strip lengths, independently of the
area. A monolithic Boolean program must fit the sampler scratch. For
longer edges a different implementation of the record writer can
instead use the individual endpoint lemmas above. -/
structure Kernel (N p t b u limit : ℕ) where
  code : ∀ {m k : ℕ}, k ≤ limit → Orientation →
    (Fin k → Fin (width b) → Fin m) → Slot N p t b m
  spec : ∀ {m k : ℕ} (h : k ≤ limit) (s : Orientation) (a : Fin k → Fin (width b) → Fin m)
    (w : Bits m), reads (code h s a) w s (unpad (fun i => coordinates b (w ∘ a i)))
  cost : ∀ {m k : ℕ} (h : k ≤ limit) (s : Orientation) (a : Fin k → Fin (width b) → Fin m),
    (code h s a).count ≤ max 1 k * (u*unit N p b)

variable {u limit : ℕ} (K : Kernel N p t b u limit)
    (thin : ∀ c i, i < W.runs A d c → W.reserved A d c i ≤ limit)

include fit in
theorem area_limit (c : Bool) (i : ℕ) (_ : i < W.runs A d c) : W.reserved A d c i ≤ b :=
  W.reserved_bound A d fit c i

def left : Menus W A d N p t b (tagWidth b) :=
  fun c i h => K.code ((Factor.port_bound W Y A d c ⟨i,h⟩).trans (thin c i h))
    (mode W Y A d c i)
    (fun j => Fin.castAdd _ ∘ wires (Factor.bound W Y A d fit) (Factor.port W A d c ⟨i,h⟩) j)

def right : Menus W A d N p t b (storeSize b) :=
  fun c i h => K.code ((address_bound W Y A d c ⟨i,h⟩).trans (thin c i h))
    (mode W Y A d c i) (wires (room W Y A d fit) (address W A d c ⟨i,h⟩))

theorem left_count : (left W Y A d fit K thin).Counts u := by
  intro c i h
  unfold left
  exact (K.cost _ _ _).trans (Nat.mul_le_mul_right _
    (max_le ((line_positive _ _ i).mp h) (Factor.port_bound W Y A d c ⟨i,h⟩)))

theorem right_count : (right W Y A d fit K thin).Counts u := by
  intro c i h
  unfold right
  exact (K.cost _ _ _).trans (Nat.mul_le_mul_right _
    (max_le ((line_positive _ _ i).mp h) (address_bound W Y A d c ⟨i,h⟩)))

theorem oldRead (x : W.Packed Y A d) (a : Choice W Y A d x) :
    (left W Y A d fit K thin).Incoming fit large (Y := Y) x (marked W Y A d x b a) := by
  apply incoming
  intro c i hi
  unfold left
  refine Eq.mp ?_ (K.spec ((Factor.port_bound W Y A d c ⟨i,hi⟩).trans
    (thin c i hi)) (mode W Y A d c i)
    (fun j => Fin.castAdd (b*sizeBits b) ∘ wires (Factor.bound W Y A d fit)
      (Factor.port W A d c ⟨i,hi⟩) j) (marked W Y A d x b a))
  congr 2
  funext j
  apply congrArg (coordinates b)
  funext k
  exact Fin.append_left _ _ _

theorem newRead (x : W.Crossed Y A d) :
    (right W Y A d fit K thin).Outgoing fit large (Y := Y) x (newTag W Y A d b x) := by
  apply outgoing
  intro c i hi
  exact K.spec _ _ _ _

end Fourier.Staircase.Profile.LocalRows
