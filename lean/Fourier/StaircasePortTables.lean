import Fourier.StaircasePortCrossCost

/-!
# Common intervals at a closed sweep site

The array is allowed to vary with the spectator. Its capacity, the
grid origin and the circuit itself depend only on public parameters.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open CliffordT Cauchy DiagramWindow RectangleSchedule RectangleSchedule.Geometry Port

def depth (N p t b : ℕ) : 0 < (allocation N p t b).d :=
  Nat.add_pos_left (by decide : 0 < 2) _

abbrev crossingWidth (N p t b : ℕ) :=
  Cross.wires (allocation N p t b) (2*b) (depth N p t b)

namespace Site
open RectangleSchedule.Edge

variable {b N : ℕ} (S : Site b) (z : S.Live)

def endpoint (j : ℕ) :=
  orient (S.geom.sign (col S.cell.2)) (z.val.val.shape (S.middle+j))

theorem endpoints : (S.endpoint z 0).card ≤ b ∧ (S.endpoint z 2).card ≤ b :=
  sector_bounds S.signs S.ready S.step ⟨z.val,z.property.some⟩ S.cap

structure Tables (N p r : ℕ) where
  rows : S.Live → Cuts.Table (allocation N p r b)
  valid : ∀ i, Cuts.Covers (S.endpoint i 0) (S.endpoint i 2) (rows i)

theorem exists_tables (N p r : ℕ) : Nonempty (S.Tables N p r) := by
  have e (i : S.Live) : ∃ T : Cuts.Table (allocation N p r b),
      Cuts.Covers (S.endpoint i 0) (S.endpoint i 2) T :=
    Cuts.short_grid (S.endpoints i).1 (S.endpoints i).2
  exact ⟨⟨fun i => (e i).choose,fun i => (e i).choose_spec⟩⟩

variable (small : b ≤ 2*N) {p r : ℕ} (K : Synthesis.Routine) (T : S.Tables N p r)

include small in
theorem extent :
    Cuts.Fits (S.endpoint z 0) (S.endpoint z 2) (allocation N p r b).d (2*b) :=
  Cuts.fits_grid p r (S.endpoints z).1 (S.endpoints z).2 small

theorem origin (p r : ℕ) : (S.board z small p r).offset = ((2*b:ℕ):ℝ) := rfl

def intervals : S.Engine N p r (crossingWidth N p r b) where
  program := Cross.word _ (2*b) (depth N p r b) K
  input i x := Cross.stateIn (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
    (S.board i small p r) (T.rows i) (S.start x i.val)
  output i y := Cross.stateOut (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
    (S.board i small p r) (T.rows i) (S.finish y i.val)
  norm i x := Cross.norm (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
    (S.board i small p r) (S.cap_degree i N p r) (T.rows i) (S.start x i.val)
  acts i x := by
    rw [S.signed_step,Cross.norm (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
      (S.board i small p r) (S.cap_degree i N p r)]
    unfold crossingWidth
    exact Cross.action (2*b) (depth N p r b) K (S.corners i) (S.cap_forced i)
      (S.board i small p r) (T.rows i) (S.cap_degree i N p r) (S.origin i small p r)
      (S.extent (p := p) (r := r) i small) (T.valid i) (S.start x i.val)

end Site
end Fourier.Staircase.Sweep
