import Fourier.OpenRadixRows

/-!
# Telescoping all live row and column permutations

The product of active permutation registers is equivalent, including
every phase, to the chronological matching assignment together with
the permutations of the original row slots. Every step uses the
single-column wiring and a reordering of tensor factors.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Shuffle
open Young Contents Young.Cut.Panel Strip DiagramWindow InputStrip Edge
open scoped Fourier.RectangleSchedule.Geometry.Shuffle
variable {n k h i r q j : ℕ} {g : Geometry} (s : g.Opposite r q)

def pendingCols (g : Geometry) (q j : ℕ) := family (fun i => column g (j+i)) (q-j)

def pending_step (g : Geometry) (lt : j < q) :
    pendingCols g q j ≃ₛ column g j ⊗ₛ pendingCols g q (j+1) := by
  unfold pendingCols
  rw [show q-j = q-(j+1)+1 by omega]
  refine (cons _ _).trans ((Wiring.refl _).pair ?_)
  apply agree
  intro i _
  rw [show j+(i+1) = j+1+i by omega]

def pending_empty (g : Geometry) (q : ℕ) : pendingCols g q q ≃ₛ unit := by
  unfold pendingCols
  rw [Nat.sub_self]
  exact nil _

def fullRows (g : Geometry) (r : ℕ) := rowPerms g (fun i => g.capacity (row i)) r

def last_rows (x : g.Seam r q q) : rowBlock x ≃ₛ fullRows g r := by
  unfold rowBlock fullRows rowPerms
  apply agree
  intro i hi
  dsimp only
  rw [Seam.level,Seam.level,UnitGrid.Slice.row_card x hi,UnitGrid.Slice.row_card x hi.le,
    rowRank,Nat.add_sub_cancel_left]

def trivial_end (e : k = 0) (f : Young.Cut.Mask n k → ℂ) (h : ∀ z, f z = 1) :
    support f ≃ₛ unit := by
  subst k
  let u : Occupied f := ⟨(),by rw [h];exact one_ne_zero⟩
  letI : Unique (support f).Label :=
    ⟨⟨u⟩,fun _ => Subtype.ext (Subsingleton.elim (α := Unit) _ _)⟩
  exact Wiring.trivial _ (fun x => h x.val)

def resume {u v w z y p : State} (step : v ⊗ₛ w ≃ₛ z ⊗ₛ y)
    (tail : u ⊗ₛ z ≃ₛ p) :
    (u ⊗ₛ v) ⊗ₛ w ≃ₛ p ⊗ₛ y :=
  (Wiring.assoc _ _ _).trans (((Wiring.refl u).pair step).trans
    ((Wiring.assoc _ _ _).symm.trans (tail.pair (Wiring.refl y))))

def advance {u v w z : State} (e : z ≃ₛ w ⊗ₛ v) : (u ⊗ₛ v) ⊗ₛ w ≃ₛ u ⊗ₛ z :=
  (Wiring.assoc _ _ _).trans ((Wiring.refl u).pair ((Wiring.swap _ _).trans e.symm))

def sweep : {j : ℕ} → (x : g.Seam r q j) → (hj : j ≤ q) →
    support (future s hj x) ⊗ₛ rowBlock x ≃ₛ fullRows g r ⊗ₛ pendingCols g q j
  | j, x, hj =>
    if lt : j < q then
      ((supportPair (g.joinMask lt) _ _ _ (future_first s lt x)).pair (Wiring.refl _)).trans
        ((resume (next s x lt) (sweep (following s lt x) lt)).trans
          (advance (pending_step g lt)))
    else by
      obtain rfl : j = q := by omega
      exact ((trivial_end (g.rest_end j) _ (future_end s x)).pair (last_rows x)).trans
        ((Wiring.swap _ _).trans ((Wiring.refl _).pair (pending_empty g j).symm))
termination_by j _ _ => q-j
decreasing_by omega

def oldRows (x : g.OpenInput r q) :=
  rowPerms g (fun i => (EndSpace.inputRows x (i+1)).card - (EndSpace.inputRows x i).card) r

def fullCols (g : Geometry) (q : ℕ) := family (column g) q

def assigned (x : g.OpenInput r q) :
    support (Inbound.raw s x) ⊗ₛ oldRows x ≃ₛ fullRows g r ⊗ₛ fullCols g q := by
  have a : rowBlock (g.firstSeam r q x) = oldRows x := by
    simp only [rowBlock,Seam.level,firstSeam,transport_shapes,Nat.add_zero,oldRows,EndSpace.inputRows]
  have b : pendingCols g q 0 = fullCols g q := by simp [pendingCols,fullCols]
  rw [← a,← b]
  exact sweep s _ _

end Fourier.RectangleSchedule.Geometry.Shuffle
