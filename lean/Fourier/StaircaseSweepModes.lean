import Fourier.StaircaseSweepCapacity
import Fourier.StaircaseSweepRate
import Fourier.StaircasePrecision
import Fourier.PaddedWindow

/-!
# A common exterior plan for all occupied cells of both sweeps

The location of the nodes uses just the two boundary partitions. The
width, coordinate bits and error budget use only public parameters.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep
open DiagramWindow RectangleSchedule RectangleSchedule.Geometry Strip

def allocation (N p t b : ℕ) : FiniteExterior.Plan :=
  ⟨Nat.sqrt (2*b)+1, 2 + sizeBits N, localBits N p t + sizeBits N, Nat.succ_pos _⟩

variable {b N p t j n : ℕ} {s : Orientation}

theorem allocation_size (hn : b ≤ 2*N) :
    (allocation N p t b).D ≤ 8*(sizeBits N + localBits N p t) := by
  have hw : FiniteExterior.width (allocation N p t b).K ≤ 3 + Fourier.Layout.ceilLog (N+1) := by
    apply Fourier.Layout.ceilLog_le_iff.mpr
    rw [pow_add]
    exact (grid_encoding (p := p) (r := t) hn).modes.trans
      (Nat.mul_le_mul_left 8 (Fourier.Layout.ceilLog_cover _))
  simp only [FiniteExterior.Plan.D,allocation,sizeBits] at hw ⊢
  omega

theorem allocation_root (hn : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    (allocation N p t b).D ≤ (8*(j+11))*(sizeBits N+p) :=
  (allocation_size hn).trans ((Nat.mul_le_mul_left _ (localBits_le ht)).trans_eq
    (Nat.mul_assoc ..).symm)

theorem allocation_capacity (hb : 1 ≤ b) :
    ((allocation N p t b).K : ℝ) ≤ 3*(b:ℝ)^(1/2 : ℝ) := by
  have u : (Nat.sqrt (2*b):ℝ)^2 ≤ 2*b := by
    rw [sq]
    exact_mod_cast Nat.sqrt_le (2*b)
  have b' : (1:ℝ) ≤ b := by exact_mod_cast hb
  have a : (Nat.sqrt (2*b):ℝ) ≤ 2*(b:ℝ)^(1/2 : ℝ) := by
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow,← Real.rpow_mul_natCast (by positivity),
      show (1/2:ℝ)*((2:ℕ):ℝ) = 1 by norm_num,Real.rpow_one]
    linarith only [u,b']
  simp only [allocation,Nat.cast_add,Nat.cast_one]
  linarith only [a,Real.one_le_rpow b' (by norm_num : (0:ℝ) ≤ 1/2)]

variable {R S : YoungDiagram} (c : Compatible R S)

theorem forced_le {h : ℕ} (P : (window c).In h) : Fintype.card (window c).Forced ≤ h :=
  Exterior.Split.fits _ ((window c).fullIn (windowNodes c) (windowWeights c) h P)

def placement (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*N) (p t : ℕ) :
    (window c).Placement (allocation N p t b) :=
  let w := gridPlacement c hr hs hn p t
  ⟨w.offset,w.x,w.y,w.x_at,w.y_at,w.x_fit,w.y_fit,w.size⟩

namespace Tile
variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    {a f : Frontier} {cell : Cell} {cs : List Cell}
    (av : Ready (W.runs A d false) (W.runs A d true) a (cell::cs))
    (adj : Adjacent (W.runs A d false) cell a f)
    (z : (W.bundle Y A d).OccupiedTile (W.runs A d false) a cell cs)

include av adj in
def coordinates (small : n ≤ b) (hn : b ≤ 2*N) (p t : ℕ) :
    (window z.1.property).Placement (allocation N p t b) :=
  placement z.1.property (W.bounds Y A d av adj z small).1
    (W.bounds Y A d av adj z small).2 hn p t

include av adj in
theorem free_degree (small : n ≤ b) :
    residual z.1.property ((W.bundle Y A d).rowSize cell z.1.val.bits) ≤ Nat.sqrt (2*b)+1 :=
  residual_bound z.1.property (W.bounds Y A d av adj z small).2 z.2

end Tile
end Fourier.Staircase.Sweep
