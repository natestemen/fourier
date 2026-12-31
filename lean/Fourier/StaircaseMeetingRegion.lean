import Fourier.StaircaseMeetingCommon

/-!
# The signed region with compact internal frontiers

At a meeting the remaining crossing task is a pair of local reversible
changes of encoding on the selected cache, two edge packets and one bit.
No hypothesis about an implementation of cache motion, routing through
the cut, or agreement of per-sector grid words is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Strip Young BandKernel.Transport

variable {n b N p t r j k : ℕ} {s : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}

def ReadyMeeting {W : Tile n} {ks : List Cell}
    (E : TapeMap n s (work N p t b j k+r)) (order : ks.Perm (W.cells ++ W.rest))
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (K : Routine) (ht : t ≤ (N+1)^j) (l base per : ℕ) : Prop :=
  let R := spec W A d fit N p t
  let port := Mobile.fits N p t b j (more N b k)
  let room := Profile.outside N p t b j (more N b k) (Lists.count N p t b)
  let w := W.meeting A d
  ∃ (T : Lists.Format N p t b) (normal : Lists.Canonical T)
    (space : W.runs A d false * W.runs A d true ≤ bitReserve b)
    (localPairs : ∀ u : Window (b := b) (W.runs A d false) (W.runs A d true),
      Pair (capacity N p t b j k) R u),
    let I := build large ht space localPairs
    (∀ u, (localPairs u).cost ≤ l*Mobile.step N p b) ∧
    ∃ (P : ∀ c : W.Segment s, Pairing (W.view c) I T large room
        (beginError N p t b w) (endError N p t b w))
      (C : ∀ c : W.Segment s, Conversions I large K T (W.view c))
      (L : Mobile.Layout (r := r) E order (pieces K normal port P (fun c => certified (C c))))
      (U V : Circuit (work N p t b j k+r)),
      (∀ c, Cauchy.Control.Runs (L.tag c) U (P c).old) ∧
      (∀ c, Cauchy.Control.Runs (L.tag c) V (P c).new) ∧
      L.enter.cost + L.leave.cost + U.length + V.length ≤ base + w.letters*per

set_option maxHeartbeats 900000 in
theorem region (P : Plan R f ds a xs) (B : Shapes R) (d : Orientation)
    (E : TapeMap n s (work N p t b j k+r)) (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (large : b ≤ 2*N) (K : Routine) (ht : t ≤ (N+1)^j)
    (l base per last : ℕ)
    (finish : ∀ {ks : List Cell} (reach : Reachable n f ks) (pe : ks.Perm ds),
      ∃ U : Update (work N p t b j k+r), U.cost ≤ last ∧
        ∀ i, U.Maps (E.encode reach ((orderEquiv (grid s) f pe).symm i)) (E.encode fv i))
    (data : ∀ {ks : List Cell} (W : Tile n) (order : ks.Perm (W.cells ++ W.rest))
      (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      W.meeting A d ∈ P.ledger B d →
      ReadyMeeting E order A d fit large K ht l base per) :
    ∃ U : Circuit (work N p t b j k+r),
      U.length ≤ ((P.ledger B d).map (bill N p b j l base per K)).sum + last ∧
      ∀ x : GroupN n → ℂ, WordSigned B d x →
        dist (eval U (E.placed av x)) (E.placed fv x) ≤
          (slots (P.ledger B d):ℝ) * tol (localBits N p t) * amplitudeNorm x := by
  refine (P.physical B d E av fv fit large (Mobile.fits N p t b j (more N b k))
    (Profile.outside N p t b j (more N b k) (Lists.count N p t b))
    (beginError N p t b) (endError N p t b) (fun _ => mul_nonneg (by positivity) (tol_nonneg _))
    (fun _ => mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _))
    (bill N p b j l base per K) last ?_ ?_).imp (fun _ h => ⟨h.1,fun x ok =>
      (h.2 x ok).trans (mul_le_mul_of_nonneg_right (loss N p t b _) (Real.sqrt_nonneg _))⟩)
  · intro ks reach pe
    obtain ⟨U,le,ok⟩ := finish reach pe
    exact ⟨U.program,U.length.trans le,Mobile.relist E fv reach pe U ok⟩
  · intro ks W order x y A w used
    obtain ⟨T,normal,space,pairs,paid,F,C,L,U,V,left,right,budget⟩ := data W order x y used
    exact registered K normal _ F C L ht paid U V left right budget

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
