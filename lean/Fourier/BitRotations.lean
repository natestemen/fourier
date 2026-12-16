import Fourier.CliffordMultiplex

/-!
# Public angle increments controlled by a bit string

The program is an executable list of gates indexed by the bits of an
angle register. Each library entry supplies just a one-qubit word. Its
half-angle, accuracy and price are separate from the emitted code.
-/

namespace Fourier.CliffordT.Rotation

variable {m r : ℕ} (o : Fin r → Fin m) (V : Fin r → Circuit 1)

/-- Execute one public word per selected bit. The controls may repeat. -/
def pulses (is : List (Fin r)) : Circuit (m+1) :=
  is.flatMap fun i => controlled (o i) (V i)

def controls : Circuit (m+1) := pulses o V (List.finRange r)

theorem pulses_length (is : List (Fin r)) :
    (pulses o V is).length = (is.map fun i => 2*(V i).length+2).sum := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    change (controlled (o i) (V i) ++ pulses o V is).length =
      2*(V i).length+2 + (is.map fun j => 2*(V j).length+2).sum
    rw [List.length_append,controlled_length,ih]

theorem controls_length :
    (controls o V).length = ∑ i, (2*(V i).length+2) := by
  rw [controls,pulses_length,← List.ofFn_eq_map,List.sum_ofFn]

noncomputable section

def sequence (b : Bits r) : List (Fin r) → Unitary 1
  | [] => LinearIsometryEquiv.refl ℂ Qubit
  | i :: is => (branch (V i) (b i)).trans (sequence b is)

def action (b : Bits r) : Unitary 1 := sequence V b (List.finRange r)

theorem pair_pulses (is : List (Fin r)) (w : Bits m) (ψ : State (m+1)) :
    pair w (eval (pulses o V is) ψ) = sequence V (w ∘ o) is (pair w ψ) := by
  induction is generalizing ψ with
  | nil => rfl
  | cons i is ih =>
    change pair w (eval (controlled (o i) (V i) ++ pulses o V is) ψ) = _
    rw [eval_append,ih,pair_controlled]
    rfl

theorem pair_controls (w : Bits m) (ψ : State (m+1)) :
    pair w (eval (controls o V) ψ) = action V (w ∘ o) (pair w ψ) :=
  pair_pulses o V _ _ _

/-- The public weights are half angles. The angle register can encode
signed increments simply by choosing negative weights. -/
def decode (a : Fin r → ℝ) (b : Bits r) : ℝ :=
  ∑ i, if b i then a i else 0

variable {V} {a η : Fin r → ℝ} {price : Fin r → ℕ}
    (ok : ∀ i, Certified (V i) (a i) (η i) (price i))

include ok in
theorem controls_cost :
    (controls o V).length ≤ ∑ i, (2*price i+2) := by
  rw [controls_length]
  exact Finset.sum_le_sum fun i _ => Nat.add_le_add_right
    (Nat.mul_le_mul_left _ (ok i).cost) _

include ok in
private theorem sequence_error (b : Bits r) (is : List (Fin r)) (x : Qubit) :
    dist (sequence V b is x)
      (rot (is.map fun i => if b i then a i else 0).sum x) ≤
      2 * (is.map η).sum * ‖x‖ := by
  induction is generalizing x with
  | nil => simp [sequence]
  | cons i is ih =>
    let φ := if b i then a i else 0
    let y := branch (V i) (b i) x
    let z := rot φ x
    have step : dist y z ≤ 2 * η i * ‖x‖ := by
      unfold y z φ
      cases hb : b i
      · simpa using mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2)
          (ok i).nonneg) (norm_nonneg x)
      · exact (ok i).error x
    let θ := (is.map fun j => if b j then a j else 0).sum
    change dist (sequence V b is y) (rot (φ+θ) x) ≤ 2 * (η i + (is.map η).sum) * ‖x‖
    rw [add_comm φ θ,← rot_add]
    refine (dist_triangle _ (sequence V b is z) _).trans ?_
    rw [(sequence V b is).isometry.dist_eq]
    have tail := ih z
    have zn : ‖z‖ = ‖x‖ := (rot φ).norm_map _
    rw [zn] at tail
    exact (add_le_add step tail).trans_eq (by ring)

include ok in
theorem action_error (b : Bits r) (x : Qubit) :
    dist (action V b x) (rot (decode a b) x) ≤ 2 * (∑ i, η i) * ‖x‖ := by
  have h := sequence_error ok b (List.finRange r) x
  rw [← List.ofFn_eq_map,List.sum_ofFn,← List.ofFn_eq_map,List.sum_ofFn] at h
  exact h

/-- All-disabled controls have zero synthesis error, even with an
imperfect rotation word. -/
theorem action_zero (V : Fin r → Circuit 1) (x : Qubit) :
    action V (fun _ => false) x = x := by
  suffices h : ∀ is, sequence V (fun _ => false) is x = x from h _
  intro is
  induction is with
  | nil => rfl
  | cons i is ih =>
    change sequence V (fun _ => false) is (branch (V i) false x) = x
    rw [branch_off,ih]

end
end Fourier.CliffordT.Rotation
