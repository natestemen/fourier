import Fourier.StaircaseCauchyRestrict

/-!
# Running the rounded processor from the retained dictionary

The dictionary on each of the parallel lanes is the one read from
the same installed mass circuit. Its order may be any order in which
the input coordinates are stored.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis
variable {a : Plan} {m n k h q : ℕ} {T : Type} (C : Catalog a m 0 h) (E : LaneMap T n m k)
    (R L : Dictionary (h+1) a.d)

structure Resident : Prop where
  fixed : ∀ t z, C.Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false))
  data : ∀ side t, Cauchy.read C E side t = choose side R L

open Fmm.Shared Fmm.Integer
theorem resident {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    {S : Strict a X Y} {p : X ⊕ Y ↪ Fin (2^height a)} {loc : Fin (Physical.wires a) ↪ Fin m}
    (held : ∀ t z, E.encode (t,z) ∘ loc = image S p) (s : T) :
    Resident (catalog (a := a) loc) E
      (read (catalog (a := a) loc) E true s) (read (catalog (a := a) loc) E false s) := by
  refine ⟨fixed held,?_⟩
  intro side t
  have e := Catalog.same_install (I := Physical.src a)
    (Raw.encodes S p).one (Raw.encodes S p).zero (held t (fun _ _ => false)) (held s (fun _ _ => false))
  have eq : read (catalog (a := a) loc) E side t = read (catalog (a := a) loc) E side s :=
    congrArg₂ Dictionary.mk (funext e.label_same) (funext (e.amount_same side))
  rw [eq]
  cases side <;> rfl

namespace Wires
variable [Fintype T] (w : Wires a n) (right : Bool) (K : Routine)
    (small : k ≤ 2^(h+1))
    (sw : Layer.wires a m (C.batch.size (2^(h+1))) k (h+1) (g a) ≤ q)
    (fw : Particle.Offer.wires a (C.rack E (w.selection right)) (Catalog.request small) ≤ q)

def pass :=
  Particle.pass a K (C.layer E (w.route right) right small) E (w.route right)
    (C.rack E (w.selection right)) (Catalog.request small) (w.selection right) sw fw

set_option maxHeartbeats 800000 in
theorem pass_runs (room : m ≤ q) (res : Resident C E R L) :
    Runs (Particle.common E room) (Particle.common E room) (w.pass C E right K small sw fw)
      (w.processor right R L) (((a.d:ℝ)+2)*(k*Fmm.Gate.allowance a)) := by
  let A := C.layer E (w.route right) right small
  have spec : A.Represents E (w.route right) (Cauchy.read C E right) :=
    Catalog.represents E (w.route right) right small res.fixed
  have ok : (C.rack E (w.selection right)).Represents E (w.selection right) (Catalog.request small)
      (Cauchy.read C E true) (Cauchy.read C E false) := C.offer E _ small res.fixed
  have mat : Particle.passMatrix a A (w.route right) (Cauchy.read C E right) (w.selection right)
      (Cauchy.read C E true) (Cauchy.read C E false) = fun _ : T => w.processor right R L :=
    funext fun t => w.processor_eq right R L A _ _ _ t rfl
      (res.data _ _) (res.data _ _) (res.data _ _)
  intro z
  have e := Particle.pass_error a K A E (w.route right) (Cauchy.read C E right)
    (C.rack E (w.selection right)) (Catalog.request small) (w.selection right)
    (Cauchy.read C E true) (Cauchy.read C E false) sw fw room spec ok z
  rw [mat] at e
  exact e

end Wires
end Fourier.Staircase.Cauchy
