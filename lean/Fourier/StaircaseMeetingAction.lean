import Fourier.StaircaseMeetingPorts

/-!
# Coherent crossing with a compact frontier

The processor is called once. All sectors share it and the unused
wires record an injective label. The bound measures the complete state
on the joint bank, including every temporary wire.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry Cauchy.Control Port Exterior.Batch
open Exchange.OpenRun

variable {b N p t r q m : ℕ} {g : Geometry} {f : Frontier} {cs : List Cell}

def Shelf.vector (R : Shelf (allocation N p t b) b r q)
    (fit : HandOff.count (allocation N p t b) ≤ m) (T : Lists.Format N p t b)
    (i : ℕ) (x : g.Cut f cs → ℂ) :=
  ∑ j, x j • ket (R.atVertex fit T i j)

variable {S : Site b} {R : Shelf (allocation N p t b) b S.rows S.cols}
    {space : S.todo.length < bitReserve b}
    {fit : HandOff.count (allocation N p t b) ≤ m} {T : Lists.Format N p t b}
    {P : Processor b N p t m} {B : Alphabet P} {C : Pair m R (window S space)}
    (ok : Local S R space fit T B C)

include ok in
theorem Local.load (x : S.Input → ℂ) :
    eval C.old (R.vector fit T (vertex S.rows S.cell) x) =
      ∑ z : S.Live, embed (tag S R z) m ((P.engine S).input z x) := by
  rw [Shelf.vector,S.sum_in,map_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [B.start,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,map_smul,Cauchy.Control.basis,ok.enter]

include ok in
theorem Local.unload (y : S.Output → ℂ) :
    eval C.new (R.vector fit T (vertex S.rows S.cell) y) =
      ∑ z : S.Live, embed (tag S R z) m ((P.engine S).output z y) := by
  rw [Shelf.vector,S.sum_out,map_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [B.finish,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,map_smul,Cauchy.Control.basis,ok.leave]

include ok in
theorem Local.act (small : b ≤ 2*N) (normal : Lists.Canonical T) (good : R.Fits S.geom)
    (x : S.Input → ℂ) :
    dist (eval (C.run P.word) (R.vector fit T (vertex S.rows S.cell) x))
      (R.vector fit T (vertex S.rows S.cell) (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * amplitudeNorm x := by
  rw [Pair.run,eval_append,eval_reverse,← (eval C.new).isometry.dist_eq
    ((eval C.new).symm _) _,LinearIsometryEquiv.apply_symm_apply,eval_append,ok.load,ok.unload]
  let labels : S.Live ↪ Bits R.width :=
    ⟨tag S R,distinct S R T small normal good space.le⟩
  let v := fun z => (P.engine S).input z x
  let w := fun z => (P.engine S).output z (S.crossing.layer x)
  have mass : ∑ z, ‖v z‖^2 = ∑ i, ‖x i‖^2 := by
    rw [← S.start_mass]
    exact Finset.sum_congr rfl fun z _ => congrArg (·^2) ((P.engine S).norm z x)
  have h := combine labels (place (front m R.width) P.word) (fun _ => P.word) v w
    (fun z => place_run (labels z) P.word) (tol_nonneg (allocation N p t b).r)
    (fun z => by rw [← P.common S]; exact (P.engine S).acts z x)
  rw [amplitudeNorm,← mass,← norm_sum labels,Real.sqrt_sq (norm_nonneg _)]
  exact h

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
