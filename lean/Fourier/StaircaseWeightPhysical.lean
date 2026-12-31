import Fourier.StaircaseWeightRegions

/-!
# Physical pivot intervals

Stable relabeling transports each selected band to one actual interval.
The abstract pivot actions there agree with the ordinary row and column
carriers, including on amplitudes outside the prepared subspace.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Contents Contents.Reading Young Carrier.Circuit Strip Bands RectangleSchedule.UnitGrid

variable {n b k q : ℕ}

def physical (m : File n b) (side : Bool) := if side then (branch m).domain else (branch m).image

def axis (side : Bool) : Axis := if side then .columns else .rows

def point (T : Slots n k) := (Young.StripSeed.band T.offset n k T.fit).slot

theorem point_original (p : Key b) (i : Fin (count n p)) :
    point (interval n p) i = position p i := by
  apply Fin.ext
  have h := i.isLt
  unfold count at h
  change min n (p.2.val * (b/M)) + i.val = p.2.val * (b/M) + i.val
  omega

private theorem consecutive (f : Fin k → Fin n)
    (h : ∀ i j : Fin k, i.val + 1 = j.val → (f i).val + 1 = (f j).val) :
    ∃ T : Slots n k, ∀ i, f i = point T i := by
  cases k with
  | zero => exact ⟨⟨0,by omega⟩,fun i => Fin.elim0 i⟩
  | succ k =>
    have eq (i : Fin (k+1)) : (f i).val = (f 0).val + i.val := by
      induction i using Fin.induction with
      | zero => simp
      | succ j ih =>
        rw [← h j.castSucc j.succ rfl,ih]
        simp [Nat.add_assoc]
    have last := eq (Fin.last k)
    rw [Fin.val_last] at last
    exact ⟨⟨(f 0).val,by omega⟩,fun i => Fin.ext (eq i)⟩

theorem packed (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) :
    ∃ T : Slots n (area a.1 j), ∀ i,
      physical m p.1 (position p (place a.1 j i)) = point T i := by
  apply consecutive
  intro i l adj
  have eq := (keyOf_band m p a ha j i).trans (keyOf_band m p a ha j l).symm
  have h : (position p (place a.1 j i) : Fin n).val + 1 =
      (position p (place a.1 j l) : Fin n).val := by
    simp only [position, place, Reading.slot]
    omega
  cases e : p.1
  · rw [e] at eq
    exact stable_next (OrderDual.toDual ∘ keyOf m false) h (congrArg OrderDual.toDual eq)
  · rw [e] at eq
    exact stable_next (keyOf m true) h eq

def target (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a) (j : ℕ) :=
  (packed m p a ha j).choose

theorem translated (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) (i : Fin (area a.1 j)) :
    physical m p.1 (position p (place a.1 j i)) = point (target m p a ha j) i :=
  (packed m p a ha j).choose_spec i

private theorem swap (T : Slots n k) (i j : Fin k) :
    T.perm (Equiv.swap i j) = Equiv.swap (point T i) (point T j) :=
  (Young.StripSeed.band T.offset n k T.fit).embed_swap i j

private theorem transport {A : Shape k} {C : Shape q} (B : Band A C) (U : Slots n q)
    (T : Slots n k) (σ : GroupN n)
    (h : ∀ i, σ (point U (B.slot i)) = point T i) (g : GroupN k) :
    σ * U.perm (B.embed g) * σ⁻¹ = T.perm g := by
  apply mul_inv_eq_iff_eq_mul.mpr
  induction g using PermLift.induction with
  | one => simp
  | step g i l _ ih =>
    rw [map_mul,map_mul,map_mul,← mul_assoc,ih,mul_assoc,B.embed_swap,swap,swap,
      Equiv.mul_swap_eq_swap_mul,h i,h l,mul_assoc]

theorem conjugate (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) (g : GroupN (area a.1 j)) :
    let σ := physical m p.1
    let B := Reading.band .horizontal (first j) (width j) a.1
    σ * (interval n p).perm (B.embed g) * σ⁻¹ = (target m p a ha j).perm g := by
  apply transport
  intro i
  rw [point_original]
  exact translated m p a ha j i

private theorem rows (f : GroupN n) : input f 1 = Axis.rows.translate f := by
  ext v u
  simp [input_apply,Axis.translate_row]

private theorem cols (f : GroupN n) : input 1 f = Axis.columns.translate f := by
  ext v u
  simp [input_apply,Axis.translate_col]

/-- The abstract conjugated action at the pivot is the actual carrier
at its new, contiguous location on the frontier. -/
theorem carrier (s : Orientation) (m : File n b) (p : Key b) (a : Index (count n p))
    (ha : m p = some a) (j : ℕ) :
    atFile s m p a.1 j = (target m p a ha j).anyCarrier (axis p.1) s (branch m).reached := by
  funext g
  have move := conjugate m p a ha j g
  dsimp only [physical] at move
  cases e : p.1 <;> simp only [e,Bool.false_eq_true,ite_false,ite_true] at move
  · simp only [atFile, Branch.atBand, embed, e, Bool.false_eq_true, ite_false, ite_true,
      MonoidHom.one_apply,mul_one,mul_inv_cancel,move,rows,Slots.anyCarrier,axis]
  · simp only [atFile, Branch.atBand, embed, e, Bool.true_eq_false, ite_false, ite_true,
      MonoidHom.one_apply,mul_one,mul_inv_cancel,move,cols,Slots.anyCarrier,axis]

end Fourier.Staircase.Cut.Axes
