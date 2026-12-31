import Fourier.StaircaseCauchyMoveCost

/-!
# Forward write and backward erasure for a strip

Both directions refer to the same canonical cache contents, including padding.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move

variable {a : Plan} {D E : YoungDiagram} {A B : ListAt a} {F : Edges a}

theorem normal_exists (hd : 0 < a.d) (small : D.card < 2^a.d)
    (cap : Nat.sqrt (2*D.card) ≤ a.K-1) : ∃ A : ListAt a, Normal D A := by
  obtain ⟨R,hR⟩ := exists_list a D cap
  have hp : Delta a D D (fun _ => ⟨0,0⟩) := by
    constructor
    · intro i
      exact ⟨Nat.two_pow_pos _,Nat.two_pow_pos _⟩
    · intro j
      simp [above,Nat.ModEq]
  obtain ⟨B,hB,_⟩ := ready hd hR hp small small (inc := 0) (Nat.two_pow_pos _) (by simp [Nat.ModEq]) cap
  exact ⟨B,hB⟩

def backward (a : Plan) (D E : YoungDiagram) :=
  (2^a.d - ((E.card-D.card)%2^a.d)) % 2^a.d

theorem strip (hd : 0 < a.d) (ha : Normal D A) (hb : Normal E B)
    (g : Grows a D E F) (small : E.card < 2^a.d) (cap : Nat.sqrt (2*E.card) ≤ a.K-1) :
    eval (circuit a hd) (ket (layout (space a)
      (input a D A (E.card-D.card) (changes a F false)) (fun _ : Fin (one a) => false))) =
      ket (layout (space a) (input a D A (E.card-D.card) (changes a F false)) (code a E B)) ∧
    eval (circuit a hd) (ket (layout (space a)
      (input a E B (backward a D E) (changes a F true)) (code a D A))) =
      ket (layout (space a) (input a E B (backward a D E) (changes a F true))
        (fun _ : Fin (one a) => false)) := by
  have s := g.card.trans_lt small
  have p := Nat.two_pow_pos a.d
  have t : E.card-D.card < 2^a.d := (Nat.sub_le _ _).trans_lt small
  have f : Delta a D E (changes a F false) := from_intervals g false
  have r : Delta a E D (changes a F true) := from_intervals g true
  constructor
  · exact write hd (ha.describes (a := a) rfl) f s small t
      (by rw [Nat.add_sub_of_le g.card]) cap hb
  · refine erase hd (hb.describes (a := a) rfl) r small s (Nat.mod_lt _ p) ?_
      ((Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 g.card)).trans cap) ha
    have eq := cancel (2^a.d) (E.card-D.card) p
    change (E.card-D.card)%2^a.d + backward a D E ≡ 0 [MOD 2^a.d] at eq
    have z := (Nat.ModEq.refl D.card).add eq
    rw [Nat.mod_eq_of_lt t,← Nat.add_assoc,Nat.add_sub_of_le g.card,Nat.add_zero] at z
    exact z

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
