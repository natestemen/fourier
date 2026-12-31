import Fourier.StaircaseEndExtrema

/-!
# Signed hand-off increments as unsigned expressions

The first and second endpoints of a horizontal change are clipped
row indices. For a vertical change they are column-group extrema.
The two signs of the multiplicity use only subtraction and a test
against zero.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group.Boxes
open RectangleSchedule CliffordT Unsigned Strip Sweep Sweep.Mobile.MeetingEdge Finset
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move

variable {n b h : ℕ} {a : FiniteExterior.Plan} {u : Scope n}
    (B : Boxes n a.d h) (s : Orientation) (bound : b+h < 2^a.d)
    (i : Fin (min h a.K)) (mem : (B.batch s bound).free ⊆ u)

def active (i : Fin (min h a.K)) := i.castLE (min_le_left h a.K)
def change (b : ℕ) (i : Fin (min h a.K)) (x : Bits n) :=
  intervals a b s (B.shape x) (i.castLE (min_le_right h a.K))

theorem unchanged (F : Finset Cell) : LocalRows.changed .horizontal F = F := by
  have e : LocalRows.rotate .horizontal = id := by funext x; simp [LocalRows.rotate]
  rw [LocalRows.changed,e,Finset.image_id]

include mem in
theorem start : Build (a.d+1) u (fun x => (B.change s b i x).lo) 4 := by
  cases s
  · exact (B.low _ bound (active i) mem).weaken (by decide)
  · have k := B.keyed _ bound (active i) mem
    simp only [unchanged] at k
    have p : b < 2^(a.d+1) := by rw [pow_succ];omega
    exact (k.lower (Build.literal _ p)).weaken (by decide)

include mem in
theorem finish : Build (a.d+1) u (fun x => (B.change s b i x).hi) 4 := by
  cases s
  · exact (B.high _ bound (active i) mem).weaken (by decide)
  · have k := B.keyed _ bound (active i) mem
    simp only [unchanged] at k
    have p : b < 2^(a.d+1) := by rw [pow_succ];omega
    have q : 1 < 2^(a.d+1) := by rw [pow_succ];have := Nat.two_pow_pos a.d;omega
    have up := k.add (Build.literal 1 q) (by
      intro x
      have e := B.index_bound .horizontal bound (active i) x
      rw [Segment.row,B.data,unchanged] at e
      change LocalRows.index (B.shape x) b (active i).val < 2^a.d at e
      rw [pow_succ]
      omega)
    exact up.lower (Build.literal _ p)

include mem in
theorem width : Build (a.d+1) u (fun x => (B.change s b i x).width) 2 := by
  cases s
  · exact (Build.literal 1 (by rw [pow_succ];have := Nat.two_pow_pos a.d;omega)).weaken
      (by decide)
  · have p := B.low _ bound (active i) mem
    have q := B.high _ bound (active i) mem
    have e : Build (a.d+1) u (fun x =>
        B.right .horizontal (active i) b x - B.left .horizontal (active i) b x) 2 :=
      (q.sub p).weaken (by decide)
    simp only [right,left,unchanged] at e
    exact e

include bound in
theorem width_limit (x : Bits n) : (B.change s b i x).width < 2^a.d := by
  have t : (active i).val < h := (active i).isLt
  cases s
  · change 1 < 2^a.d
    omega
  · have e := B.last_bound .horizontal bound (active i) x
      (LocalRows.index (B.shape x) b i.val)
    rw [unchanged] at e
    exact (Nat.sub_le _ _).trans_lt e

theorem signed {d k : ℕ} {f : Scalar n} (p : Build (d+1) u f k) (le : k ≤ 4)
    (small : ∀ x, f x < 2^d) :
    Build (d+1) u (fun x => (2^d - f x % 2^d)%2^d) 16 := by
  have e : (fun x => (2^d - f x % 2^d)%2^d) =
      fun x => if 0 < f x then 2^d-f x else 0 := by
    funext x
    rw [Nat.mod_eq_of_lt (small x)]
    split
    · exact Nat.mod_eq_of_lt (by have := small x;omega)
    · next h => rw [Nat.eq_zero_of_not_pos h,Nat.sub_zero,Nat.mod_self]
  rw [e]
  have big : 2^d < 2^(d+1) := Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self _)
  have z := Build.literal (s := u) 0 (Nat.two_pow_pos (d+1))
  exact (z.choose p ((Build.literal _ big).sub p) z).weaken (by omega)

include mem in
theorem amount (r : Bool) :
    Build (a.d+1) u (fun x => DeltaRead.increment a r (B.shape x).card) 16 := by
  cases r
  · exact (B.occupied _ bound mem).weaken (by decide)
  · exact signed (B.occupied _ bound mem) (by decide) (fun x => by have := B.size x;omega)

include mem in
theorem entry (r low w : Bool) :
    Build (a.d+1) u (fun x => number (edge a r (B.change s b i x) low) w) 16 := by
  cases w
  · cases low
    · exact (B.finish _ bound i mem).weaken (by decide)
    · exact (B.start _ bound i mem).weaken (by decide)
  · by_cases eq : low = r
    · simp only [number,edge,eq,↓reduceIte,Nat.mod_eq_of_lt (B.width_limit s bound i _)]
      exact (B.width _ bound i mem).weaken (by decide)
    · simp only [number,edge,eq,↓reduceIte]
      exact signed (B.width _ bound i mem) (by decide) (B.width_limit s bound i)

end Fourier.Staircase.Profile.EdgeScan.Group.Boxes
