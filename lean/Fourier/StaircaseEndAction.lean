import Fourier.StaircaseEndExit

/-!
# Operator bounds for the two streaming endpoint words

The departure is valid on the whole packed space. Reversing the
entrance therefore gives a compression on the intended signed image.
Both inequalities include all temporary registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Formats
open CliffordT CliffordT.Synthesis Sweep Peel Strip Format
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

variable {N p t b n j k u v : ℕ} {s : Orientation} {W : Tile n} {Y : W.place.Exit s}
    {A : W.Shapes} {d : Orientation} {z : (W.place.active Y).Ends}
    {fit : n ≤ b} {large : b ≤ 2*N} (C : Formats W Y A d z fit large p t k)
    (m : ℕ) (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)

local notation "room" => outside N p t b j k m
local notation "size" => Profile.width N p b j k m

theorem old_basis (x : W.Packed Y A d) :
    (C.front m ht K P).exactOp (supplied b size x) =
      ∑ i, W.incomingProfile Y A d x i • ket (W.fromBits Y d fit large p t room i) := by
  refine Eq.trans ?_ (Entry.sum W Y A d x fit large room).symm
  unfold front
  refine cascade (n := Profile.space N p t b (tagWidth b) (2*b)) (q := Site.fullSize b size)
    (α := Choice W Y A d x)
    (β := Fill (W.place.active Y).left) (γ := Fill (W.place.active Y).right)
    ((C.route m ht).pulse K) (Reserve.left fit K W Y A d P)
    (first large p ht k m) (C.printOld m ht) (supplied b size x)
    (fun a => neutral (marked W Y A d x b a) (empty N p t b))
    (fun a U S => neutral (marked W Y A d x b a) (oldInk W Y A d fit N p t x U S))
    (fun a U S => Entry.page W Y A d x a U S room)
    (Factor.mass W Y A d x)
    (fun U S => rowState x (Packet.reference _) U * columnState x (Packet.reference _) S)
    (fun a U S => Inbound.prepared (W.mixed Y A d) x (U,S,a))
    ((C.route m ht).actAt K x) (Reserve.left_at fit K W Y A d large P x)
    (fun a U S => (Inbound.prepared_eq (W.mixed Y A d) x (U,S,a)).symm) ?_
  intro a U S nz
  exact print_at (first large p ht k m) room
    (C.enter.mount (tape_size N p t le_rfl) (ordinary_size N p t b) p j m)
    (marked W Y A d x b a) (oldInk W Y A d fit N p t x U S)
    (prior W Y A d N p t b x a U S)
    (C.oldMap x a U S (Entry.readable W Y A d x a U S nz))

theorem new_basis (x : W.Crossed Y A d) :
    (C.back m ht K Q).exactOp (supplied b size x) =
      ∑ i, W.outgoingProfile Y A d z x i • ket (W.toBits Y d fit large p t z room i) := by
  unfold back
  exact exit_basis (N := N) (p := p) (t := t) (b := b) (n := n) (m := size)
    (s := s) (W := W) (Y := Y) (A := A) (d := d) (z := z) (fit := fit) (large := large) room (last large p ht k m)
    (supplied b size) (newTag W Y A d b) (Wire.openTray (last large p ht k m)) (C.printNew m ht)
    (Reserve.right fit K W Y A d Q) x
    (Wire.openTray_at (last large p ht k m) (newTag W Y A d b x))
    (Reserve.right_at fit K W Y A d large Q x z)
    (fun U S h => print_at (last large p ht k m) room
      (C.exit.mount (tape_size N p t (Nat.le_add_right _ _)) (ordinary_size N p t b) p j m)
      (newTag W Y A d b x) (newInk W Y A d fit N p t x U S)
      (later W Y A d N p t b x U S) (C.newMap x U S h))

theorem oldForward (small : (W.meeting A d).cells ≤ bitReserve b) (x : W.Packed Y A d → ℂ) :
    dist (eval (C.front m ht K P).gates (recorded b size x))
      (W.oldState Y d fit large room (Wave.synth (W.incomingProfile Y A d) x)) ≤
      (3*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r) * amplitudeNorm x := by
  rw [← C.err_front m ht K P]
  exact approximate _ _ _ _ (Store.injective (ready_initial _ _)
    ((W.packed_le Y A d).trans fit) (W.bundle_balance Y A d)
    ((cell_count _ _).trans_le small)) (C.old_basis m ht K P)

theorem newForward (x : W.Crossed Y A d → ℂ) :
    dist (eval (C.back m ht K Q).gates (recorded b size x))
      (W.newState Y d z fit large room (Wave.synth (W.outgoingProfile Y A d z) x)) ≤
      (((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r) * amplitudeNorm x := by
  rw [← C.err_back m ht K Q]
  exact approximate _ _ _ _ (Store.injective (RectangleSchedule.UnitGrid.Slice.Place.end_ready _ _)
    ((W.packed_le Y A d).trans fit) (W.bundle_balance Y A d) (Nat.zero_le _)) (C.new_basis m ht K Q)

end Fourier.Staircase.Profile.EdgeScan.Formats
