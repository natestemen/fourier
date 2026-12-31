import Fourier.StaircaseMeetingCrossing

/-!
# Reducing the regional hypothesis to the two exterior changes of format

No crossing program, cache movement, processor encoder, agreement of
per-sector lists or interior cost inequality occurs in the hypothesis.
The only circuit data beyond the two endpoint words are the Boolean
address changes and their action with the exterior tag present.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Adapter
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Strip Young BandKernel.Transport

variable {n b N p t r j k : ℕ} {s : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}

def Endpoints {W : Tile n} {ks : List Cell}
    (E : TapeMap n s (work N p t b j k+r)) (order : ks.Perm (W.cells ++ W.rest))
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (pos : 0 < b) (large : b ≤ 2*N) (K : Routine) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Operations N p t b)
    (base per : ℕ) (space : (W.meeting A d).cells ≤ bitReserve b) : Prop :=
  let w := W.meeting A d
  let I := install pos large ht T normal ops W A d fit space k
  let port := Mobile.fits N p t b j (more N b k)
  let room := Profile.outside N p t b j (more N b k) (Lists.count N p t b)
  let C := fun c : W.Segment s =>
    certified (conversions pos large ht T normal ops W A d fit space k K (W.view c))
  ∃ (P : ∀ c : W.Segment s, Pairing (W.view c) I T large room
      (beginError N p t b w) (endError N p t b w))
    (L : Mobile.Layout (r := r) E order (pieces K normal port P C))
    (U V : Circuit (work N p t b j k+r)),
    (∀ c, Cauchy.Control.Runs (L.tag c) U (P c).old) ∧
    (∀ c, Cauchy.Control.Runs (L.tag c) V (P c).new) ∧
    L.enter.cost + L.leave.cost + U.length + V.length ≤ base + w.letters*per

variable {W : Tile n} {ks : List Cell} {E : TapeMap n s (work N p t b j k+r)}
    {order : ks.Perm (W.cells ++ W.rest)} {A : W.Shapes} {d : Orientation} {fit : n ≤ b}
    {pos : 0 < b} {large : b ≤ 2*N} {K : Routine} {ht : t ≤ (N+1)^j}
    {T : Lists.Format N p t b} {normal : Lists.Canonical T} {ops : Operations N p t b}
    {base per : ℕ} {space : (W.meeting A d).cells ≤ bitReserve b}

set_option maxHeartbeats 800000 in
theorem certify
    (boundary : Endpoints E order A d fit pos large K ht T normal ops base per space) :
    ReadyMeeting E order A d fit large K ht (rate j) base per := by
  obtain ⟨P,L,U,V,old,new,cost⟩ := boundary
  let I := install pos large ht T normal ops W A d fit space k
  exact ⟨T,normal,space,I.script.pair,paid pos large ht T normal ops W A d fit space k K,P,
    fun c => conversions pos large ht T normal ops W A d fit space k K (W.view c),L,U,V,old,new,cost⟩

set_option maxHeartbeats 800000 in
theorem region (P : Plan R f ds a xs) (B : Shapes R) (d : Orientation)
    (E : TapeMap n s (work N p t b j k+r)) (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (K : Routine) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Operations N p t b)
    (base per last : ℕ)
    (finish : ∀ {ks : List Cell} (reach : Reachable n f ks) (pe : ks.Perm ds),
      ∃ U : Update (work N p t b j k+r), U.cost ≤ last ∧
        ∀ i, U.Maps (E.encode reach ((orderEquiv (grid s) f pe).symm i)) (E.encode fv i))
    (reserve : ∀ w ∈ P.ledger B d, w.cells ≤ bitReserve b)
    (data : ∀ {ks : List Cell} (W : Tile n) (order : ks.Perm (W.cells ++ W.rest))
      (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      ∀ used : W.meeting A d ∈ P.ledger B d,
      Endpoints E order A d fit pos large K ht T normal ops base per (reserve _ used)) :
    ∃ U : Circuit (work N p t b j k+r),
      U.length ≤ ((P.ledger B d).map (MeetingEdge.bill N p b j (rate j) base per K)).sum + last ∧
      ∀ x : GroupN n → ℂ, WordSigned B d x →
        dist (eval U (E.placed av x)) (E.placed fv x) ≤
          (slots (P.ledger B d):ℝ) * tol (localBits N p t) * amplitudeNorm x :=
  MeetingEdge.region P B d E av fv fit large K ht (rate j) base per last finish
    (fun W order x y used => certify (data W order x y used))

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Adapter
