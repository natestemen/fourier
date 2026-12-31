import Fourier.StaircaseEndLayers

/-!
# Conjugating the two endpoint preparations

Only a pair of exact wire permutations surrounds a complete pass.
In particular the number of permutations is independent of the
number and length of the lines.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound
open RectangleSchedule.UnitGrid Sweep Strip CliffordT CliffordT.Synthesis Equiv Finset Peel

variable {n b N p t u q : ℕ} {s : Orientation} {W : Tile n} {A : W.Shapes} {d : Orientation}
    (fit : n ≤ b) (K : Routine) (π : Perm (Fin q)) (L : Layers W A d N p t b q)

def pulse :=
  let r := Pulse.literal (shuffle N p t b π)
  (r.thenDo (L.both fit K)).thenDo r.undo

theorem err :
    (pulse fit K π L).err = ((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp [pulse,Layers.error]

theorem cost (qfit : q ≤ tagWidth b) (paid : L.Priced (16*u*unit N p b)) :
    (pulse fit K π L).gates.length ≤ 6*carrier N b +
      (W.meeting A d).letters * (16*u*unit N p b + Step.cost (allocation N p t b) K) := by
  simp only [pulse,Pulse.length_then,Pulse.length_undo,Pulse.gates_literal]
  have f := (shuffle_cost (N := N) (p := p) (t := t) (b := b) π).trans
    (Nat.mul_le_mul_left _ (tape_size N p t qfit))
  exact (Nat.add_le_add (Nat.add_le_add f (L.cost fit K paid)) f).trans_eq (by ring)

theorem undo (x : Bits q) (w : page N p t b) :
    (Pulse.literal (shuffle N p t b π)).undo.exactOp (neutral (x ∘ π) w) = neutral x w :=
  unshuffle_at π x w

variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation) (large : b ≤ 2*N)

def left (P : Words N p t b (tagWidth b) u) :=
  pulse fit K (old W Y A d fit) (enter W A d fit P)

def right (Q : Words N p t b (storeSize b) u) :=
  pulse fit K (new W Y A d fit) (leave W A d fit Q)

include large in
theorem left_at (P : Words N p t b (tagWidth b) u) (x : W.Packed Y A d)
    (a : Choice W Y A d x) :
    (left fit K W Y A d P).exactOp (neutral (Profile.marked W Y A d x b a) (empty N p t b)) =
      ∑ U, ∑ S, (rowState x (Packet.reference _) U * columnState x (Packet.reference _) S) •
        neutral (Profile.marked W Y A d x b a) (oldInk W Y A d fit N p t x U S) := by
  rw [left,pulse,Pulse.step,Pulse.step,Pulse.literal_at,shuffle_at,
    Layers.old_prepare _ K (enter_at W Y A d fit large P x a)]
  simp only [map_sum,map_smul,undo]

include large in
theorem right_at (Q : Words N p t b (storeSize b) u) (x : W.Crossed Y A d)
    (z : (W.place.active Y).Ends) :
    (right fit K W Y A d Q).exactOp (neutral (newTag W Y A d b x) (empty N p t b)) =
      ∑ U, ∑ S, exitWeight W Y A d z x U S •
        neutral (newTag W Y A d b x) (newInk W Y A d fit N p t x U S) := by
  rw [right,pulse,Pulse.step,Pulse.step,Pulse.literal_at,shuffle_at,
    Layers.new_prepare _ K (leave_at W Y A d fit large Q x) z]
  simp only [map_sum,map_smul,undo]

end Fourier.Staircase.Profile.EdgeScan.Reserve
