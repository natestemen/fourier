import Fourier.StaircasePortHandOff

/-!
# Changing the cached diagram across a strip

Keep both signed edge records fixed, write the next canonical cache
and clear the previous one. On exit the live diagram has changed
banks. The two sorts and their histories share a single scratch bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.HandOff
open CliffordT Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Exterior.Batch FiniteExterior

variable (a : Plan) (hd : 0 < a.d)

abbrev count := width (one a) (one (patch a)) (Move.space a)

def pass : Circuit (count a) :=
  place (wires (one a) (one (patch a)) (Move.space a) false) (Move.circuit a hd) ++
  place (wires (one a) (one (patch a)) (Move.space a) true) (Move.circuit a hd)

theorem price : count a ≤ 700*a.K*a.D^3 ∧ (pass a hd).length ≤ 40000*a.K*a.D^3 := by
  obtain ⟨q,g⟩ := Move.resource a hd
  constructor
  · have h := Move.input_size a
    have e := (Cauchy.Cuts.size_mono a).2
    unfold Move.qubits Move.bits at q
    unfold Move.bits at h
    unfold count width
    linarith only [q,h,e,Nat.zero_le (one a),Nat.zero_le (a.K*a.D)]
  · rw [pass,List.length_append,place_length,place_length]
    exact (Nat.add_le_add g g).trans_eq (by ring)

variable {a} {D E : YoungDiagram} {A B : Cauchy.Cuts.Runs.ListAt a} {F : Edges a}

def both (a : Plan) (D E : YoungDiagram) (F : Edges a) (x y : Bits (one a)) :=
  pair (d := one a) (r := one (patch a)) (Move.space a)
    (Fin.append x (phase a (E.card-D.card) (changes a F false)))
    (Fin.append y (phase a (backward a D E) (changes a F true)))

set_option maxHeartbeats 1200000 in
theorem move (ha : Normal D A) (hb : Normal E B) (g : Grows a D E F)
    (small : E.card < 2^a.d) (cap : Nat.sqrt (2*E.card) ≤ a.K-1) :
    eval (pass a hd) (ket (both a D E F (code a D A) (fun _ => false))) =
      ket (both a D E F (fun _ => false) (code a E B)) := by
  obtain ⟨f,r⟩ := Move.strip hd ha hb g small cap
  let x := phase a (E.card-D.card) (changes a F false)
  let y := phase a (backward a D E) (changes a F true)
  have first := apply_at false (Move.circuit a hd) (Fin.append (code a D A) x)
    (fun _ => false) (code a E B) y f
  have last := apply_at true (Move.circuit a hd) (Fin.append (code a E B) y)
    (code a D A) (fun _ => false) x r
  unfold bank at first last
  simp only [Bool.false_eq_true,if_false,if_true] at first last
  unfold both count
  rw [pass,eval_append,first]
  exact last

end Fourier.Staircase.Port.HandOff
