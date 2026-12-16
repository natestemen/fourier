import Fourier.PrimarySlotRanks
import Fourier.PanelDestination

/-!
# The physical image of each row interval

The diagram ranks at any seam define a list of disjoint physical
intervals. A stable exchange of run indices carries each entire
interval to the corresponding destination, including empty rows.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Series
open Finset
variable {n m k r : ℕ} {X Y : Series n r} {Z : Plan r}

structure Follows (X : Series n r) (Y : Series m r) (Z : Plan r) : Prop where
  start : X.cut 0 = Y.cut 0
  lengths : ∀ i : Fin r, Y.amount (Z.perm i).val = X.amount i.val

def block (X : Series n r) (i : Fin r) : Finset (Fin n) :=
  segment n (X.cut i.val) (X.cut (i.val+1))

theorem mem_block (X : Series n r) (i : Fin r) (t : Fin n) :
    t ∈ X.block i ↔ X.cut i.val ≤ t.val ∧ t.val < X.cut (i.val+1) := by
  simp [block,segment]

theorem block_eq (X : Series n r) (i : Fin r) :
    X.block i = run X.labels (i.natAdd (X.cut 0)) := by
  ext t
  rw [mem_block,in_run]

theorem block_card (X : Series n r) (i : Fin r) :
    (X.block i).card = X.amount i.val := by rw [block_eq,run_size]

theorem in_cut (X : Series n r) (i : Fin r) (t : Fin n) (ht : t ∈ X.block i)
    {a : ℕ} (ha : a ≤ r) : t.val < X.cut a ↔ i.val < a := by
  obtain ⟨lo,up⟩ := (X.mem_block i t).mp ht
  exact ⟨fun h => not_le.mp fun e => h.not_ge ((X.mono e i.isLt.le).trans lo),
    fun h => up.trans_le (X.mono h ha)⟩

theorem in_block (X : Series n r) (t : Fin n) (h : X.cut 0 ≤ t.val) :
    ∃ i, t ∈ X.block i := by
  obtain ⟨i,j,e⟩ := X.locate t h
  exact ⟨i,(X.mem_block _ _).mpr (e ▸ X.bounds i j)⟩
theorem Follows.image (h : Follows X Y Z) (i : Fin r) :
    Y.block (Z.perm i) = (X.block i).image (X.physical Z).perm := by
  rw [block_eq,block_eq,← (X.order Z).slots,X.names_run]
  ext t
  rw [mem_run,mem_run,← X.destination Y Z h.start h.lengths,Function.comp_apply]
  have eq : X.samePrefix Y h.start ((Z.perm i).natAdd (X.cut 0)) =
      (Z.perm i).natAdd (Y.cut 0) :=
    Fin.ext (show X.cut 0 + _ = Y.cut 0 + _ by rw [h.start])
  exact ⟨fun a => (X.samePrefix Y h.start).injective (a.trans eq.symm),fun e => (congrArg (X.samePrefix Y h.start) e).trans eq⟩

theorem Follows.moves (h : Follows X Y Z) (i : Fin r) (t : Fin n) (ht : t ∈ X.block i) :
    (X.physical Z).perm t ∈ Y.block (Z.perm i) := by
  rw [h.image]
  exact mem_image_of_mem _ ht

theorem earlier (X : Series n r) (Z : Plan r) (t : Fin n) (h : t.val < X.cut 0) :
    (X.physical Z).perm t = t := by
  apply Fin.ext
  erw [Plan.at_slot,if_pos (h.trans_le (X.mono (Nat.zero_le Z.a) (Z.ab.trans (Z.bc.trans Z.fit))))]

end Fourier.Young.Cut.Panel.Series

namespace Fourier.RectangleSchedule.Geometry.Seam
open Young Young.Cut.Panel
variable {g : Geometry} {j q r : ℕ}

def bands (x : g.Seam r q j) : Series (g.rank j) r where
  g := g
  D i := x.shape (r-i+j)
  valid _ hi := x.rows_valid hi
  finish := x.level_top

theorem band_cut (x : g.Seam r q j) (i : ℕ) : x.bands.cut i = x.level i := rfl

end Fourier.RectangleSchedule.Geometry.Seam
