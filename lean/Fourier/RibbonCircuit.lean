import Fourier.RibbonInput

/-!
# Forward and reverse exterior circuits on arbitrary signed vectors

Coherent compression by the two strip pulls leaves the lower tableau
as a spectator. The only operation on each midpoint register is the
signed exterior transform or its adjoint.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.DiagramWindow.Ribbon
open Contents Young Young.Cut.Panel Young.StripSeed Secondary Strip Carrier.Circuit

section
variable {m h k : ℕ} {K : Shape m} {B : Shape (m+k+h)} {z : Tableau B → ℂ}

def advance (V : Tableau K) (R : Source .horizontal K B) (Y : Tableau B) :=
  ∑ S : Target .horizontal K B, (after V S Y : ℂ) *
    exterior (parameters R).1 (parameters R).2 S R

def retreat (V : Tableau K) (S : Target .horizontal K B) (Y : Tableau B) :=
  ∑ R : Source .horizontal K B, (before V R Y : ℂ) *
    (exterior (reverse_parameters S).1 (reverse_parameters S).2)ᴴ R S

theorem advance_exact (V : Tableau K) (R : Source .horizontal K B) :
    advance V R = young B (exchange m h k) (fun Y => (before V R Y : ℂ)) := by
  funext Y
  rw [advance,← exchange_vector]
  change ((∑ W, (representation _).rep B _ Y W * before V R W : ℝ) : ℂ) = _
  simp only [Complex.ofReal_sum,Complex.ofReal_mul]
  rfl

theorem retreat_exact (V : Tableau K) (S : Target .horizontal K B) :
    retreat V S = young B (exchange m h k)⁻¹ (fun Y => (after V S Y : ℂ)) := by
  funext Y
  rw [retreat,← reverse_vector]
  change ((∑ W, (representation _).rep B _ Y W * after V S W : ℝ) : ℂ) = _
  simp only [Complex.ofReal_sum,Complex.ofReal_mul]
  rfl

def forward (m h k : ℕ) (B : Shape (m+k+h)) (z : Tableau B → ℂ) :=
  resolve (B := B) (d := .vertical) (e := .horizontal) (r := m+h)
    rfl (Nat.add_right_comm m k h) (fun V R => advance V R) z

def backward (m h k : ℕ) (B : Shape (m+k+h)) (z : Tableau B → ℂ) :=
  resolve (B := B) (d := .horizontal) (e := .vertical) (r := m+k)
    rfl rfl (fun V S => retreat V S) z

theorem forward_exact (first : SignedAt (young B) m h .vertical z)
    (second : SignedAt (young B) (m+h) k .horizontal z) :
    forward m h k B z = young B (exchange m h k) z := by
  have endChar := swap_character second
  rw [Nat.add_right_comm m h k] at endChar
  rw [act_resolve rfl (Nat.add_right_comm m k h) (swap_character first) endChar,forward]
  simp only [resolve,advance_exact]
  rfl

theorem backward_exact (first : SignedAt (young B) m k .horizontal z)
    (second : SignedAt (young B) (m+k) h .vertical z) :
    backward m h k B z = young B (exchange m h k)⁻¹ z := by
  rw [act_resolve rfl rfl (swap_character first) (swap_character second),backward]
  simp only [resolve,retreat_exact]
  rfl

end

theorem inverse_exchange (m h k : ℕ) :
    (exchange m h k)⁻¹ = Benes.put m (show m+(k+h) ≤ m+k+h by omega) (Young.Cut.exchange k h) := by
  apply Equiv.ext
  intro i
  apply (exchange m h k).injective
  rw [← Equiv.Perm.mul_apply,mul_inv_cancel,Equiv.Perm.one_apply]
  let j := Benes.put m (show m+(k+h) ≤ m+k+h by omega) (Young.Cut.exchange k h) i
  have eq : j.val = if i.val < m then i.val else if i.val < m+k then i.val+h
      else if i.val < m+(k+h) then i.val-k else i.val := Benes.panel_at _ i
  change i = exchange m h k j
  by_cases lo : j.val < m
  · rw [exchange_prefix _ _ _ _ lo]
    exact Fin.ext (by split_ifs at eq <;> omega)
  apply Fin.ext
  by_cases hi : j.val < m+h
  · rw [exchange_left _ _ _ _ (by omega) hi]
    split_ifs at eq <;> omega
  · rw [exchange_right _ _ _ _ (by omega)]
    split_ifs at eq <;> omega

end Fourier.DiagramWindow.Ribbon
