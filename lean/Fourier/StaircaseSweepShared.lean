import Fourier.StaircaseSweepPackage

/-!
# A registered meeting from Boolean boundary conversions

The public gate list can be common to all exterior cuts. In that
case the core is just a placement on the first bank. The general
constructor also accepts a single controlled word indexed by the
unchanged exterior labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open BandKernel.Transport Strip CliffordT Cauchy Particle.Tagged

variable {n b N m p t r : ℕ} {s d : Orientation} {xs : List Cell}
    {W : Tile n} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}
    {ports : data (allocation N p t b) ≤ m} {room : externalBits N p t b ≤ Site.fullSize b m}
    {ε δ : ℝ}

structure Layout (E : TapeMap n s (Site.fullSize b m+r))
    (order : xs.Perm (W.cells ++ W.rest))
    (pieces : W.Sections A d fit large ports room s ε δ) where
  tag : W.Segment s ↪ Bits r
  enter : Update (Site.fullSize b m+r)
  leave : Update (Site.fullSize b m+r)
  start : ∀ (av : Reachable n W.entry xs) (c : W.Segment s) (i : W.Input (W.view c)),
    enter.Maps (E.encode av ((orderEquiv (grid s) W.entry order).symm (W.before s ⟨c,i⟩)))
      (Fin.append (W.fromBits (W.view c) d fit large p t room i) (tag c))
  stop : ∀ (c : W.Segment s) (i : W.Output (W.view c)),
    leave.Maps (E.encode W.finish (W.after s ⟨c,i⟩))
      (Fin.append (W.toBits (W.view c) d fit large p t (W.roots (W.view c)) room i) (tag c))

namespace Layout
variable {E : TapeMap n s (Site.fullSize b m+r)} {order : xs.Perm (W.cells ++ W.rest)}
    {pieces : W.Sections A d fit large ports room s ε δ} (L : Layout E order pieces)

def shared (G : Circuit (Site.fullSize b m+r))
    (run : ∀ c, Control.Runs (L.tag c) G (pieces.words c)) :
    E.Shared W order A d fit large ports room ε δ where
  words := pieces
  load := L.enter.program
  core := G
  unload := L.leave.program
  join := pack L.tag
  isometry := isometry L.tag
  starts av x := package L.tag (E.encode av) (fun c => W.fromBits (W.view c) d fit large p t room)
    ((W.before s).trans (orderEquiv (grid s) W.entry order).symm) L.enter (L.start av) x
  runs := control L.tag G pieces.words run
  stops y := package L.tag (E.encode W.finish) (fun c => W.toBits (W.view c) d fit large p t
    (W.roots (W.view c)) room) (W.after s) L.leave L.stop y

theorem cost (G : Circuit (Site.fullSize b m+r))
    (run : ∀ c, Control.Runs (L.tag c) G (pieces.words c)) :
    (L.shared G run).gates.length ≤ L.enter.cost + G.length + L.leave.cost := by
  change (L.enter.program ++ G ++ reverse L.leave.program).length ≤ _
  rw [List.length_append,List.length_append,reverse_length]
  exact Nat.add_le_add (Nat.add_le_add_right L.enter.length _) L.leave.length

def common (G : Circuit (Site.fullSize b m)) (same : ∀ c, pieces.words c = G) :
    E.Shared W order A d fit large ports room ε δ :=
  L.shared (place (Control.front _ r) G) (fun c => by rw [same]; exact Control.place_run _ _)

theorem common_cost (G : Circuit (Site.fullSize b m)) (same : ∀ c, pieces.words c = G) :
    (L.common G same).gates.length ≤ L.enter.cost + G.length + L.leave.cost := by
  apply (L.cost _ _).trans
  rw [place_length]

end Layout
end Fourier.Staircase.Sweep.Mobile
