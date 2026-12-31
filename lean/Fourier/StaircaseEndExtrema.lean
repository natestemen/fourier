import Fourier.StaircaseEndBoxes
import Fourier.StaircaseMeetingPack

/-!
# The occupied group keys and extrema fit the arithmetic precision

For a column group the same bounds follow after interchanging the
two decoded coordinates. The guard bit permits the literal modulus
for signed widths and the unclipped successor of a row.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group.Boxes
open RectangleSchedule CliffordT Unsigned Strip Sweep Sweep.Mobile.MeetingEdge Finset

variable {n d b h : ℕ} (B : Boxes n d h) (s : Orientation) (bound : b+h < 2^d)
    (i : Fin h) (x : Bits n)

theorem size : (B.shape x).card ≤ h := by
  unfold shape LocalRows.unpad
  exact card_image_le.trans ((card_filter_le _ _).trans_eq (card_fin _))

include bound in
theorem entries (p : Cell) (hp : p ∈ LocalRows.changed s (B.shape x)) (pos : 0 < h) :
    p.1 < 2^d ∧ p.2+1 < 2^d := by
  obtain ⟨p,hitem,rfl⟩ := mem_image.mp hp
  obtain ⟨l,_,rfl⟩ := mem_image.mp hitem
  have h := B.fits x l
  cases s <;> simp only [LocalRows.rotate,Prod.fst_swap,Prod.snd_swap,↓reduceIte,
    reduceCtorEq] <;> omega

theorem index_bound : (B.batch s bound).row i x < 2^d := by
  rw [Segment.row,B.data]
  change LocalRows.index _ b _ < _
  rw [LocalRows.index]
  split
  · next hi =>
    have k : ∀ u ∈ LocalRows.names (LocalRows.changed s (B.shape x)), u < 2^d := by
      intro u hu
      obtain ⟨p,hp,rfl⟩ := mem_image.mp hu
      exact (B.entries s bound x p hp (Nat.zero_lt_of_lt i.isLt)).1
    exact k _ (Subtype.property _)
  · omega

include bound i in
theorem last_bound (j : ℕ) :
    LocalRows.last (LocalRows.changed s (B.shape x)) j < 2^d := by
  have pos := Nat.two_pow_pos d
  suffices w : LocalRows.last (LocalRows.changed s (B.shape x)) j ≤ 2^d-1 by omega
  rw [LocalRows.last]
  apply Finset.sup_le
  intro p hp
  split
  · have := (B.entries s bound x p hp (Nat.zero_lt_of_lt i.isLt)).2
    omega
  · exact Nat.zero_le _

variable {u : Scope n} (mem : (B.batch s bound).free ⊆ u)

include mem in
theorem occupied : Build (d+1) u (fun x => (B.shape x).card) 0 := by
  have eq : (fun x => (B.shape x).card) = (B.batch s bound).count :=
    funext fun _ => (B.count s bound _).symm
  rw [eq]
  exact Build.saved (mem (Or.inl rfl))

include mem in
theorem keyed : Build (d+1) u (fun x => LocalRows.index (LocalRows.changed s (B.shape x)) b i.val) 0 := by
  have e : Build (d+1) u ((B.batch s bound).row i) 0 :=
    Build.saved (mem (Or.inr ⟨i,Or.inl rfl⟩))
  convert e using 1
  funext x
  rw [Segment.row,B.data]
  rfl

def left (i : Fin h) (b : ℕ) (x : Bits n) :=
  let F := LocalRows.changed s (B.shape x)
  LocalRows.first F (LocalRows.index F b i.val)
def right (i : Fin h) (b : ℕ) (x : Bits n) :=
  let F := LocalRows.changed s (B.shape x)
  LocalRows.last F (LocalRows.index F b i.val)

include mem in
theorem low : Build (d+1) u (B.left s i b) 0 := by
  have e : Build (d+1) u ((B.batch s bound).first i) 0 :=
    Build.saved (mem (Or.inr ⟨i,Or.inr (Or.inl rfl)⟩))
  convert e using 1
  funext x
  rw [Segment.first,Segment.row,B.data]
  rfl

include mem in
theorem high : Build (d+1) u (B.right s i b) 0 := by
  have e : Build (d+1) u ((B.batch s bound).last i) 0 :=
    Build.saved (mem (Or.inr ⟨i,Or.inr (Or.inr rfl)⟩))
  convert e using 1
  funext x
  rw [Segment.last,Segment.row,B.data]
  rfl

end Fourier.Staircase.Profile.EdgeScan.Group.Boxes
