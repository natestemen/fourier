import Fourier.StaircaseSweepSite

/-!
# Public-width ports for the occupied sectors of a mixed slot

The saved spectator is never summed out. Each tag selects its degree,
its sign decoration and both endpoints of the common particle plan.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep.Site
open DiagramWindow RectangleSchedule RectangleSchedule.Geometry Particle.Tagged CliffordT

variable {b N p t q : ℕ} (S : Site b) (z : S.Live)

abbrev degree := S.geom.rowSize S.cell z.val.val.bits
abbrev corners := z.val.property

theorem cap_forced : Fintype.card (window (S.corners z)).Forced ≤ S.degree z :=
  forced_le _ z.property.some

def board (small : b ≤ 2*N) (p t : ℕ) :
    (window (S.corners z)).Placement (allocation N p t b) :=
  let h := sector_bounds S.signs S.ready S.step ⟨z.val,z.property.some⟩ S.cap
  placement _ h.1 h.2 small p t

variable (small : b ≤ 2*N) (fit : data (allocation N p t b) ≤ q)

theorem cap_degree (N p t : ℕ) :
    residual (S.corners z) (S.degree z) ≤ (allocation N p t b).K :=
  residual_bound _ (sector_bounds S.signs S.ready S.step
    ⟨z.val,z.property.some⟩ S.cap).2 z.property.some

def load (x : S.Input → ℂ) : State q :=
  Marks.load (S.corners z) (decoration (S.corners z)) (S.cap_forced z)
    (S.board z small p t) fit (S.cap_degree z N p t) (S.start x z.val)

def unload (y : S.Output → ℂ) : State q :=
  Marks.unload (S.corners z) (decoration (S.corners z)) (S.cap_forced z)
    (S.board z small p t) fit (S.cap_degree z N p t) (S.finish y z.val)

theorem load_norm (x : S.Input → ℂ) : ‖S.load z small fit x‖ = ‖S.start x z.val‖ :=
  Marks.load_norm _ _ _ _ _ _ _

theorem unload_norm (y : S.Output → ℂ) : ‖S.unload z small fit y‖ = ‖S.finish y z.val‖ :=
  Marks.unload_norm _ _ _ _ _ _ _

def ReadyPair (r l : Circuit q) : Prop :=
  let a := allocation N p t b
  let w := S.board z small p t
  let c := S.corners z
  Rounded fit w.size r (source a (count c)) (colLaunch (geometry c w) w.size (input_cap c w)) ∧
  Rounded fit w.size l (source a (X := (window c).X) rfl)
    (rowLaunch (geometry c w) w.size (input_cap c w))

theorem signed_step (x : S.Input → ℂ) :
    S.finish (S.crossing.layer x) z.val =
      (Marks.core (S.corners z) (S.degree z) (decoration (S.corners z))).toEuclideanLin
        (S.start x z.val) := S.section_eq _ _

set_option maxHeartbeats 500000 in
theorem one {r l : Circuit q} (ok : S.ReadyPair z small fit r l) (x : S.Input → ℂ) :
    dist (eval (circuit fit r l) (S.load z small fit x))
      (S.unload z small fit (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * ‖S.start x z.val‖ := by
  rw [load,unload,S.signed_step]
  obtain ⟨hr,hl⟩ := ok
  exact Marks.physical (r := r) (l := l) (S.corners z) (decoration (S.corners z)) (S.cap_forced z)
    (S.board z small p t) fit (S.cap_degree z N p t) hr hl (S.start x z.val)

end Fourier.Staircase.Sweep.Site
