import Fourier.StaircaseEndShared

/-!
# A signed region with compiled compact sweeps and endpoint scanners

Every meeting is placed on the same public bank. The only conditional
circuit implementations in the meeting-specific input are the codec,
the deterministic signed label changes, and their joint controls.
The rate for the charged arithmetic queries, sampler calls and all
internal moves is independent of the exterior sector count.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Region
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary BandKernel.Transport Young Sweep
open Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

variable {N p t b j k c n u v l z : ℕ} {f a : Frontier} {ds xs : List Cell}
    {R : Partition n}

theorem signed (P : Plan R f ds a xs) (B : Shapes R) (d s : Orientation)
    (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (K : Routine) (ht : t ≤ (N+1)^j)
    (T : Port.Lists.Format N p t b) (norm : Port.Lists.Canonical T)
    (ops : Sweep.Mobile.MeetingEdge.Adapter.Operations N p t b)
    (lhs : Words N p t b (tagWidth b) u) (rhs : Words N p t b (storeSize b) v)
    (law : Unsigned.Compiler c) (sort : Group.Compiler l) (le : Group.cost l N b ≤ k)
    (reserve : ∀ w ∈ P.ledger B d, w.cells ≤ bitReserve b)
    (data : ∀ (W : Tile n) (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      ∀ used : W.meeting A d ∈ P.ledger B d,
      Data W s A d fit pos large ht T norm ops (reserve _ used) sort le c z) :
    let E := Outside.tape s fit (work N p t b j k c)
    ∃ U : Circuit (total N p t b j k c),
      U.length ≤ ((P.ledger B d).map (Sweep.Mobile.MeetingEdge.bill N p b j
        (Sweep.Mobile.MeetingEdge.Adapter.rate j) (fixed N p t b j k z) (per K N p b j u v c) K)).sum ∧
      ∀ x : GroupN n → ℂ, WordSigned B d x →
        dist (eval U (E.placed av x)) (E.placed fv x) ≤
          (Mobile.slots (P.ledger B d):ℝ) * tol (localBits N p t) * amplitudeNorm x :=
  Wide.region P B d s av fv fit pos large K ht T norm ops
    (ports N p t b j k c) (room N p t b j k c) (width large p t j k c)
    (fixed N p t b j k z) (per K N p b j u v c) reserve
    (fun W A => Budget.fits (spec W A d fit N p t) j k c (core N p t b j))
    (fun W x y used => boundary K lhs rhs law (data W x y used))

end Fourier.Staircase.Profile.EdgeScan.Region
