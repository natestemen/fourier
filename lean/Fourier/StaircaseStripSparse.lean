import Fourier.StaircaseStripPublic
import Fourier.StaircaseExchangeCorners

/-!
# The endpoint plan for the rounded exchange

A removable corner in either orientation indexes a distinct positive
row length of the original diagram. Use the smaller of the ambient
square-root capacity and the public rounded bound. This is the same
record format as in a compressed Fourier sweep.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Sparse
open CliffordT CliffordT.Synthesis Contents Strip Young FiniteExterior Sweep
open YoungDiagram Finset PanelScale

theorem vertical (D : YoungDiagram) :
    Diagram.count .vertical D ≤ (Primary.lengths D).card := by
  change (Rows.corners D.transpose).card ≤ _
  apply card_le_card_of_injOn Nat.succ
  · intro j hj
    have drop := (mem_filter.mp hj).2
    let i := D.transpose.rowLen (j+1)
    have inside : (i,j) ∈ D := by
      simpa only [mem_transpose,Prod.swap_prod_mk] using
        (mem_iff_lt_rowLen.mpr drop : (j,i) ∈ D.transpose)
    have out : (i,j+1) ∉ D := by
      have e : (j+1,i) ∉ D.transpose := fun h => (lt_irrefl i) (mem_iff_lt_rowLen.mp h)
      simpa only [mem_transpose,Prod.swap_prod_mk] using e
    have t : D.rowLen i = j+1 := le_antisymm
      (le_of_not_gt (fun h => out (mem_iff_lt_rowLen.mpr h)))
      (Nat.succ_le_of_lt (mem_iff_lt_rowLen.mp inside))
    exact mem_image.mpr ⟨i,(Primary.occupied_iff _ _).mpr (by omega),t⟩
  · exact Nat.succ_injective.injOn

theorem both (s : Orientation) (D : YoungDiagram) :
    Diagram.count s D ≤ (Primary.lengths D).card := by
  cases s
  · exact vertical D
  · exact Primary.drop_count D (Rows.corners D) (fun _ hi => (mem_filter.mp hi).2)

def rows (b m : ℕ) := min (Public.rows m) (3*Primary.cutWidth b m)

def allocate (N p t b m : ℕ) : Plan :=
  ⟨rows b m + 1, 2 + sizeBits N, localBits N p t + sizeBits N, Nat.succ_pos _⟩

variable {N p t b m j u h l g : ℕ} {B D : YoungDiagram}

theorem cap (s : Orientation) (area : B.card ≤ m) (few : Primary.Sparse m b g D)
    (sub : B ≤ D) (near : g ≤ B.card) : Diagram.count s B ≤ rows b m := by
  refine le_min (Public.capacity s area) ((both s B).trans ?_)
  have e : ((Primary.lengths B).card:ℝ) ≤ 3*(Primary.cutWidth b m:ℝ) :=
    (few B sub near).trans (mul_le_mul_of_nonneg_left (Nat.le_ceil _) (by norm_num))
  exact_mod_cast e

theorem actual (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) (area : D.card ≤ m)
    (sub : B ≤ Primary.rounded D (Primary.steps b m) 0)
    (near : (Primary.rounded D (Primary.steps b m) 0).card-B.card ≤ b)
    (s : Orientation) : Diagram.count s B ≤ rows b m := by
  have small := RectangleSchedule.Geometry.size_le (sub.trans (Primary.rounded_le _ _ _))
  exact cap s (small.trans area)
    (Exchange.sparse_round big wide dense area rfl near) sub le_rfl

theorem grid (size : m ≤ 2*N) (area : B.card ≤ m) :
    m+B.card+rows b m < 2^(allocate N p t b m).d := by
  apply lt_of_le_of_lt _ (Public.fits (p := p) (t := t) area size)
  exact Nat.add_le_add_left (min_le_left _ _) _

theorem modes : (allocate N p t b m).K ≤ (allocation N p t m).K :=
  Nat.add_le_add_right (min_le_left _ _) _

theorem modes_cut : (allocate N p t b m).K ≤ 3*Primary.cutWidth b m+1 :=
  Nat.add_le_add_right (min_le_right _ _) _

theorem root (size : m ≤ 2*N) (ht : t ≤ (N+1)^j) :
    (plan (allocate N p t b m)).D ≤ Public.scale j*(sizeBits N+p) := by
  have mono : FiniteExterior.width (allocate N p t b m).K ≤
      FiniteExterior.width (allocation N p t m).K :=
    Fourier.Layout.ceilLog_le_iff.mpr ((Nat.add_le_add_right modes _).trans
      (Fourier.Layout.ceilLog_cover _))
  apply le_trans _ (Public.root (p := p) size ht)
  exact Nat.add_le_add_right (Nat.add_le_add_left mono _) _

theorem spare (N p t b m : ℕ) : rows b m < (allocate N p t b m).K := Nat.lt_succ_self _

theorem precision (le : l ≤ 2*N) (b m : ℕ) :
    l * tol (allocate N p t b m).r ≤ tol (localBits N p t) :=
  Public.precision (b := m) le

def word (N p t b m u : ℕ) (K : Routine) (f : Fin l ↪ Fin h) :=
  Tape.circuit (allocate N p t b m) u (rows b m) K (spare N p t b m).le f

theorem price (K : Routine) (size : m ≤ 2*N) (ht : t ≤ (N+1)^j) (f : Fin l ↪ Fin h) :
    (word N p t b m u K f).length ≤
      l*(Public.rate K j*(3*Primary.cutWidth b m+1)*(sizeBits N+p)^6) := by
  apply (Tape.gates _ _ _ _ _ _).trans
  apply Nat.mul_le_mul_left
  unfold Step.cost Public.rate
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left _ modes_cut)
    (Nat.pow_le_pow_left (root (b := b) (p := p) size ht) 6)).trans
  exact le_of_eq (by ring)

theorem space (size : m ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Tape.wires (allocate N p t b m) u (rows b m) h ≤ h*(2+sizeBits N+1)+u+
      10^23*(3*Primary.cutWidth b m+1)*Public.scale j^5*(sizeBits N+p)^5 := by
  apply (Tape.space _ _ _ (spare N p t b m).le h).trans
  apply Nat.add_le_add_left
  unfold Step.workspace
  exact (Nat.mul_le_mul (Nat.mul_le_mul_left _ modes_cut)
    (Nat.pow_le_pow_left (root (p := p) size ht) 5)).trans_eq (by ring)

end Fourier.Staircase.Peel.Sparse
