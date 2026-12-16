import Fourier.ColumnTurn
import Fourier.SweepBlocks
import Fourier.SweepCircuit

/-!
# Full two-index QFT by coherent singleton columns

Starting with a scalar identity, each column multiplexes the smaller
columns, then applies a single crossing. The outer sweep uses the same
column for every spectator tableau of a fixed shape. All equivalences
below concern the full linear maps. A crossing is an ideal matrix here,
with no primitive gate cost assigned to it.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid.Column
open Contents OneBox

variable {n k : ℕ}

/-- Recursive factorization, using only the normalized one-particle
tables and the deterministic tableau and tag operations. -/
def network : (d : ℕ) → (μ : Shape d) → Matrix (Destination μ) (Source μ) ℂ
  | 0, _ => Matrix.of fun _ _ => 1
  | d+1, μ => turn μ * frontWith μ (network d)

theorem network_eq (μ : Shape n) : network n μ = matrix μ := by
  induction n with
  | zero =>
    ext v u
    change 1 = oneBox v.1.property v.2 u.1 u.2
    rw [← kernel_eq, ← contentKernel_eq]
    rfl
  | succ n ih =>
    rw [network, funext ih]
    exact factorization μ

/-- The literal inverse uses adjoints in reverse chronological order. -/
theorem network_adjoint (μ : Shape (n+1)) :
    (network (n+1) μ)ᴴ = (frontWith μ (network n))ᴴ * (turn μ)ᴴ := by
  rw [network, Matrix.conjTranspose_mul]

def layer (d : ℕ) := assembleSweep (network d)

theorem layer_eq (d : ℕ) : layer d = sweepMatrix d := assembleSweep_eq network_eq

theorem layer_unitary (d : ℕ) :
    (layer d)ᴴ * layer d = 1 ∧ layer d * (layer d)ᴴ = 1 := by
  rw [layer_eq]
  exact ⟨sweepMatrix_columns d,sweepMatrix_rows d⟩

def run : (d : ℕ) → (GroupN d → ℂ) → Label d → ℂ
  | 0 => fun x _ => x 1
  | d+1 => fun x => layer d *ᵥ Function.uncurry
      (fun i => run d fun g => x (cosets d (i,g)))

theorem run_eq (x : GroupN n → ℂ) : run n x = fourier n x := by
  rw [← grid_eq]
  induction n with
  | zero => rfl
  | succ d ih => simp only [run, layer_eq, sweepMatrix_mulVec, grid, ih]

def forward (n : ℕ) : (k : ℕ) → Cut.Space n k → Label (n+k) → ℂ
  | 0 => fun y => y ()
  | k+1 => fun y => layer (n+k) *ᵥ Function.uncurry
      (fun i => forward n k fun a => y (i,a))

def backward (n : ℕ) : (k : ℕ) → (Label (n+k) → ℂ) → Cut.Space n k
  | 0 => fun y _ => y
  | k+1 => fun y a => backward n k (fun l => ((layer (n+k))ᴴ *ᵥ y) (a.1,l)) a.2

theorem forward_eq (x : Cut.Space n k) : forward n k x = Cut.suffix n k x := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [forward, layer_eq, sweepMatrix_mulVec, Cut.suffix, ih]

theorem backward_eq (y : Label (n+k) → ℂ) : backward n k y = Cut.reverse n k y := by
  induction k with
  | zero => rfl
  | succ k ih =>
    funext a
    simp only [backward, layer_eq, sweepMatrix_adjoint, Function.uncurry, ih, Cut.reverse]

theorem cancel (g : GroupN (n+k)) (z : Label (n+k) → ℂ) :
    forward n k (Cut.action g (backward n k z)) = Cut.left g z := by
  rw [forward_eq, backward_eq, Cut.cancel]

/-- The batch tests can use the concrete column network at every cut. -/
theorem batch_iff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
    (mid : Cut.Mask n k → Label n → E) (out : Label (n+k) → E) (ts : List (Hybrid.Step E)) :
    Cut.Batch mid out ts ↔ ∀ a l, Hybrid.Valid ts (mid a l) ∧
      Hybrid.spec ts (mid a l) = ∑ t, forward n k (Cut.point a l) t • out t := by
  simp only [Cut.Batch, Cut.emit, forward_eq]

end Fourier.Young.Grid.Column
