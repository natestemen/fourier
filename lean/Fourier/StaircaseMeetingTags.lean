import Fourier.StaircaseMeetingTransport

/-!
# Spectator sectors of a crossing on the compact storage

Remove both incident fields and the consumed bit. The remaining
records are identical before and after the swap, and distinguish all
occupied sectors. The one-sided reconstruction goes forward on the
prefix and backward on the suffix.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Port RectangleSchedule RectangleSchedule.Geometry

variable {b N p t : ℕ} (S : Site b)
    (R : Shelf (allocation N p t b) b S.rows S.cols)

def incident (c : Cell) (e : Edge) := e = .row c.1 ∨ e = .col c.2

def sample (z : S.Live) : S.Input := S.crossing.incoming ⟨z.val,z.property.some⟩

def tag (z : S.Live) : Bits R.width :=
  R.pack (Store.pending (bitReserve b) z.val.val.bits)
    (fun e => if incident S.cell e then fun _ => false else R.blocks (sample S z) e)

theorem visible (z : S.Live) (j : ℕ) (ne : j ≠ S.middle+1) :
    (sample S z).shape j = z.val.val.shape j := Function.update_of_ne ne _ _

theorem active {z : S.Live} {e : Edge} (m : e ∈ initial S.rows S.cols)
    (hit : incident S.cell e) : tag S R z ∘ R.slot m = (fun _ => false) := by
  rw [tag,R.at_slot,if_pos hit]

theorem off {z : S.Live} {e : Edge} (m : e ∈ initial S.rows S.cols)
    (miss : ¬incident S.cell e) :
    tag S R z ∘ R.slot m = R.blocks (sample S z) e := by
  rw [tag,R.at_slot,if_neg miss]

theorem quiet {z u : S.Live} (eq : tag S R z = tag S R u) (i : Fin S.src.length)
    (l : i.val ≠ S.middle) (r : i.val ≠ S.middle+1) :
    R.blocks (sample S z) (S.src.get i) = R.blocks (sample S u) (S.src.get i) := by
  have sep := (S.ready.swapAt S.step).rest_edges i.val (S.src.get i) l r
    (List.getElem?_eq_getElem i.isLt)
  have ne : ¬ incident S.cell (S.src.get i) := not_or.mpr sep
  have mem := member S.ready i
  rw [← off S R mem ne (z := z),← off S R mem ne (z := u),eq]

variable (T : Lists.Format N p t b) (small : b ≤ 2*N) (normal : Lists.Canonical T)
    (good : R.Fits S.geom)

include small normal good in
theorem sides {z u : S.Live} (eq : tag S R z = tag S R u) (i : ℕ)
    (hi : i < S.src.length) (l : i ≠ S.middle) (r : i ≠ S.middle+1) :
    z.val.val.shape i = u.val.val.shape i ↔ z.val.val.shape (i+1) = u.val.val.shape (i+1) := by
  have a := R.neighbors T small normal good S.ready ⟨i,hi⟩ (sample S z) (sample S u)
    (quiet S R eq ⟨i,hi⟩ l r)
  change (sample S z).shape i = (sample S u).shape i ↔
    (sample S z).shape (i+1) = (sample S u).shape (i+1) at a
  rw [visible S z _ r,visible S u _ r,visible S z _ (by omega),visible S u _ (by omega)] at a
  exact a

include small normal good in
theorem right {z u : S.Live} (eq : tag S R z = tag S R u) (j : ℕ) (hj : S.middle+2 ≤ j) :
    z.val.val.shape j = u.val.val.shape j := by
  suffices h : ∀ n i, S.src.length ≤ i+n → S.middle+2 ≤ i →
      z.val.val.shape i = u.val.val.shape i from h S.src.length j (by omega) hj
  intro n
  induction n with
  | zero =>
    intro i hi _
    rw [z.val.val.outside.finish i hi,u.val.val.outside.finish i hi]
  | succ n ih =>
    intro i hi lo
    by_cases h : i < S.src.length
    · exact (sides S R T small normal good eq i h (by omega) (by omega)).mpr
        (ih (i+1) (by omega) (by omega))
    · rw [z.val.val.outside.finish _ (by omega),u.val.val.outside.finish _ (by omega)]

include small normal good in
theorem distinct (enough : S.todo.length ≤ bitReserve b) : Function.Injective (tag S R) := by
  intro z u eq
  have p := Store.pending_inj enough (R.pending_eq eq)
  refine Subtype.ext (Subtype.ext (Spectator.ext p ?_))
  funext i
  induction i with
  | zero => rw [z.val.val.outside.start,u.val.val.outside.start]
  | succ i ih =>
    by_cases h : i < S.src.length
    · by_cases middle : i = S.middle
      · rw [middle]
        exact z.val.val.blank.trans u.val.val.blank.symm
      by_cases q : i = S.middle+1
      · exact right S R T small normal good eq (i+1) (by omega)
      exact (sides S R T small normal good eq i h middle q).mp ih
    · rw [z.val.val.outside.finish _ (by omega),u.val.val.outside.finish _ (by omega)]

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
