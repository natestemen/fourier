import Fourier.StaircaseFourierSlices
import Fourier.StaircaseFourierSocketAction

/-!
# Installing the two controlled endpoint changes in a scheduled meeting

The logical bank may be scattered over records and stationary wires.
The conditions on the placement concern bit strings and instructions.
They imply the required quantum identity on every input.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform.Timed.Factory
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {m n b p k q r base per : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)} {F : Factory m p b k}
  {space : (W.meeting A d).cells ≤ bitReserve b}

theorem Instrument.price (I : F.Instrument s order A d fit)
    (budget : I.outer.enter.cost + I.outer.leave.cost + I.left.length + I.right.length ≤
      base + (W.meeting A d).letters*per) :
    I.word.length ≤ bill m p b 4 (Adapter.rate 4) base per F.K (W.meeting A d) := by
  have prices : (F.install A d fit I.space).script.Priced (Adapter.rate 4*Mobile.step m p b) :=
    fun w => Adapter.priced F.pos F.large (le_refl ((m+1)^4)) (format F.small p)
      (format_valid F.small p) F.ops d F.K _ w 0
  have h : ((F.install A d fit I.space).middle F.large F.K (format F.small p)).length ≤
      (W.meeting A d).cells * cellBill m p b 4 (Adapter.rate 4) F.K :=
    middle_length (F.install A d fit I.space) F.large (le_refl ((m+1)^4)) F.K
      (format F.small p) prices
  rw [← I.literal]
  apply (I.outer.cost _ (fun c => coherent F.K (format_valid F.small p) (port m p b k)
    I.ends (F.sound A d fit I.space) I.left I.right c _ (I.incoming c) (I.outgoing c))).trans
  rw [Mobile.MeetingEdge.joined,List.length_append,List.length_append,reverse_length,place_length,bill]
  change I.outer.enter.cost + (I.left.length +
      ((F.install A d fit I.space).middle F.large F.K (format F.small p)).length +
      I.right.length) + I.outer.leave.cost ≤ _
  omega

theorem ofBoundary (order : ks.Perm (W.cells ++ W.rest))
    (width : externalBits m p (slots m) b + Chunks.Position.cutBits b +
      Chunks.Position.cutBits b + r ≤ work m p (slots m) b 4 k)
    (data : Wide.Boundary W s A d fit F.pos F.large (le_refl ((m+1)^4))
      (format F.small p) (format_valid F.small p) F.ops space (enough m p k A d fit)
      (room m p b k) r base per) :
    ∃ I : F.Instrument s order A d fit,
      I.word.length ≤ bill m p b 4 (Adapter.rate 4) base per F.K (W.meeting A d) := by
  obtain ⟨codec,P,U,V,before,after,budget⟩ := data
  obtain ⟨L,eq,cost⟩ := Outside.layout codec order
    (pieces F.K (format_valid F.small p) (port m p b k) P (F.sound A d fit space)) width
  have left : ∀ c, Cauchy.Control.Runs (L.tag c) U (P c).old := by rw [eq]; exact before
  have right : ∀ c, Cauchy.Control.Runs (L.tag c) V (P c).new := by rw [eq]; exact after
  refine ⟨⟨space,P,L,U,V,left,right⟩,Instrument.price _ ?_⟩
  exact (Nat.add_le_add_right (Nat.add_le_add_right cost _) _).trans budget

theorem place_self (U : Circuit r) : place (Function.Embedding.refl _) U = U := by
  induction U with
  | nil => rfl
  | cons g gs ih =>
    change g.place _ :: place _ gs = _
    rw [ih]
    cases g <;> rfl

theorem Instrument.fitted (I : F.Instrument s order A d fit)
    {plug : Bits (payload b m p k) ↪ Bits q} {gs : Circuit q}
    (f : Fin (payload b m p k) ↪ Fin q)
    (read : ∀ x, plug x ∘ f = x)
    (same : ∀ x y, SameOutside f (plug x) (plug y))
    (word : gs = place f I.word) : I.Matches plug gs := by
  subst gs
  intro av v _
  have h := Routing.Resident.commute read same (Function.Embedding.refl _) I.word
    ((layout m p k s fit).placed av v)
  rw [place_self] at h
  exact h

end Fourier.Staircase.Transform.Timed.Factory
