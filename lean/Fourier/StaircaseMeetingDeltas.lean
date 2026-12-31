import Fourier.StaircaseMeetingTasks

/-!
# Reconstructing both neighbors of the working shape

The forward crossing reads two increasing changes. On exit the
changes are decreasing. The same sorted update program suffices
for both directions, because each packet contains both signs.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch Port Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move
open Young.StripSeed Strip RectangleSchedule.Geometry
open Exchange.OpenRun.Padding.Active

namespace DeltaRead
variable {α : Type} {b h u k n : ℕ} {a : FiniteExterior.Plan}
    {D E : YoungDiagram} {s : Orientation}

def increment (a : FiniteExterior.Plan) (r : Bool) (m : ℕ) :=
  if r then (2^a.d-m%2^a.d)%2^a.d else m

def lane (a : FiniteExterior.Plan) (r : Bool) (i : Fin (one (patch a))) :=
  HandOff.addr (one a + one (patch a)) (Cauchy.Cuts.Runs.Move.space a) r (Fin.natAdd (one a) i)

theorem phase_at (r : Bool) (i : Fin (one (patch a))) (C : Finset Contents.Cell) :
    raw a h b s C (lane a r i) =
      phase a (increment a r C.card) (changes a (clipped a b h s C) r) i := by
  cases r <;> simp only [raw,lane,HandOff.addr,loaded,HandOff.pair,Bool.false_eq_true,
    ↓reduceIte,Fin.append_left,Fin.append_right,increment]

theorem access {X : α → Bits n} (C : α → Finset Contents.Cell) (s : α → Orientation)
    (r : Bool) (b : ℕ) (e : Wires X (fun z => packet a h b (s z) (C z))) :
    Wires X (fun z =>
      phase a (increment a r (C z).card) (changes a (clipped a b h (s z) (C z)) r)) := by
  intro i
  by_cases hi : lane a r i ∈ Set.range (wire a h)
  · obtain ⟨j,hj⟩ := hi
    have t (z : α) : packet a h b (s z) (C z) j =
        phase a (increment a r (C z).card) (changes a (clipped a b h (s z) (C z)) r) i := by
      rw [packet,Function.comp_apply,hj,phase_at]
    rcases e j with ⟨l,f⟩|⟨y,f⟩
    · exact .inl ⟨l,fun z => (t z).symm.trans (f z)⟩
    · exact .inr ⟨y,fun z => (t z).symm.trans (f z)⟩
  · exact .inr ⟨false,fun z => (phase_at (a := a) (h := h) (s := s z) (b := b) r i _).symm.trans
      (empty a h b (s z) (C z) _ hi)⟩

variable {A B : ListAt a}

theorem area (r : Bool) (le : D.card ≤ E.card) (small : E.card < 2^a.d) :
    (if r then E else D).card + increment a r (E.card-D.card) ≡
      (if r then D else E).card [MOD 2^a.d] := by
  cases r with
  | false => simp [increment,Nat.add_sub_of_le le,Nat.ModEq]
  | true =>
    have t : E.card-D.card < 2^a.d := (Nat.sub_le _ _).trans_lt small
    have z := (Nat.ModEq.refl D.card).add (cancel (2^a.d) (E.card-D.card) (Nat.two_pow_pos _))
    rw [Nat.mod_eq_of_lt t,← Nat.add_assoc,Nat.add_sub_of_le le,Nat.add_zero] at z
    simpa only [increment,Nat.mod_eq_of_lt t,↓reduceIte] using z

set_option maxHeartbeats 725000 in
theorem calculate (hd : 0 < a.d) (r : Bool) (ha : Normal D A) (hb : Normal E B)
    (v : Valid s D E) (cap : E.card ≤ b) (bits : b < 2^a.d)
    (room : Nat.sqrt (2*E.card) ≤ a.K-1) (le : E.card-D.card ≤ h) :
    let C := E.cells \ D.cells
    Port.Join.answer (job a hd)
      (Fin.append (if r then code a E B else code a D A)
        (phase a (increment a r C.card) (changes a (clipped a b h s C) r))) =
      (if r then code a D A else code a E B) := by
  intro C
  have g := clipped_grows (a := a) (b := b) (h := h) v cap (room.trans (Nat.sub_le _ _)) bits le
  have size : C.card = E.card-D.card :=
    Finset.card_sdiff_of_subset (YoungDiagram.cells_subset_iff.mpr v.le)
  have small := cap.trans_lt bits
  have s := g.card.trans_lt small
  rw [size]
  cases r
  · exact update hd (ha.describes rfl) (from_intervals g false) s small
      (inc := increment a false (E.card-D.card)) ((Nat.sub_le _ _).trans_lt small)
      (area false g.card small) room hb
  · exact update hd (hb.describes rfl) (from_intervals g true) small s
      (inc := increment a true (E.card-D.card)) (Nat.mod_lt _ (Nat.two_pow_pos _))
      (area true g.card small) ((Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 g.card)).trans room) ha


variable (B : Setup b a u) (price : a.K*a.D^3 ≤ u)
    (room : Nat.sqrt (2*b) ≤ a.K-1) {x : α → Bits n}

include price room in
theorem neighbor (r : Bool) (s : α → Orientation) (D E : α → YoungDiagram)
    (nz : 0 < n) (v : ∀ z, Valid (s z) (D z) (E z)) (cap : ∀ z, (E z).card ≤ b)
    (le : ∀ z, (E z).card-(D z).card ≤ h)
    (cache : Wires x (fun z => if r then code a (E z) (B.data (E z)) else
      code a (D z) (B.data (D z))))
    (edge : Wires x (fun z => packet a h b (s z) ((E z).cells \ (D z).cells))) :
    CanWrite u 651 x (fun z => if r then code a (D z) (B.data (D z)) else
      code a (E z) (B.data (E z))) := by
  have patch := access (a := a) (h := h) (fun z => (E z).cells \ (D z).cells) s r b edge
  have e := CanWrite.wires B.library nz (cache.append patch)
  apply CanWrite.follow (v := 1) (w := 650) e
  refine ⟨job a B.depth,?_,fun z => ?_⟩
  · exact (Cauchy.Cuts.Runs.Move.size a B.depth).trans
      (by rw [mul_assoc];exact Nat.mul_le_mul_left _ price)
  have dc := (size_le (v z).le).trans (cap z)
  exact calculate B.depth r (B.normal _ dc) (B.normal _ (cap z)) (v z) (cap z)
    (by have := B.space;omega)
    ((Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 (cap z))).trans room) (le z)

end DeltaRead
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
