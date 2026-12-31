import Fourier.ProbabilityRotation

/-!
# From four coordinate fields to an order bit and a squared gap

Subtract the cross sums with their carries retained. The borrow is the
order bit. On the sorted pair the low part is the exact unsigned content
gap. Its full schoolbook square supplies the denominator for the rotation.
-/

namespace Fourier.Staircase.Switch
open CliffordT Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic
open Boolean.Compare (value value_lt)

structure Wires (n w : ℕ) where
  ctrl : Fin n
  row₁ : Word w n
  col₁ : Word w n
  row₂ : Word w n
  col₂ : Word w n

namespace Wires

variable {n w : ℕ} (a : Wires n w)

def cross (x : Bits n) := value (x ∘ a.row₁) + value (x ∘ a.col₂)
def other (x : Bits n) := value (x ∘ a.row₂) + value (x ∘ a.col₁)

abbrev k₁ (w : ℕ) := 2 + 5*w
abbrev k₂ (w : ℕ) := k₁ w + 5*w
abbrev k₃ (w : ℕ) := k₂ w + 5*(w+1)
abbrev k₄ (w : ℕ) := extent (k₃ w) (w+1) (w+1)

def base : Program n 2 := seed .nil a.ctrl

def first : Result n (k₁ w) w :=
  ripple false a.base (zeroRef n) w (Fin.castAdd 2 ∘ a.row₁) (Fin.castAdd 2 ∘ a.col₂)

def second : Result n (k₂ w) w :=
  ripple false a.first.program (lift (Nat.le_add_right 2 (5*w)) (zeroRef n)) w
    (Fin.castAdd (k₁ w) ∘ a.row₂) (Fin.castAdd (k₁ w) ∘ a.col₁)

def diff : Result n (k₃ w) (w+1) :=
  ripple true a.second.program (lift (by unfold k₂ k₁; omega : 2 ≤ k₂ w) (zeroRef n)) (w+1)
    (lift (Nat.le_add_right _ _) ∘ a.first.output) a.second.output

def square : Bundle n (k₄ w) ((w+1)+(w+1)) :=
  multiply a.diff.program (lift (by unfold k₃ k₂ k₁; omega : 2 ≤ k₃ w) (zeroRef n))
    a.diff.digits (w+1) a.diff.digits

theorem base_zero (x : Bits n) : a.base.values x (zeroRef n) = false :=
  seed_zero .nil a.ctrl x

theorem base_one (x : Bits n) : a.base.values x (oneRef n) = true :=
  seed_one .nil a.ctrl x

theorem keeps₁ : Keeps a.base a.first.program := ripple_keeps _ _ _ _ _
theorem keeps₂ : Keeps a.base a.second.program :=
  a.keeps₁.trans (ripple_keeps _ _ _ _ _) (Nat.le_add_right 2 _)
theorem keeps₃ : Keeps a.base a.diff.program :=
  a.keeps₂.trans (ripple_keeps _ _ _ _ _) (by unfold k₂ k₁; omega)
theorem keeps₄ : Keeps a.base a.square.program :=
  a.keeps₃.trans (multiply_keeps _ _ _ _) (by unfold k₃ k₂ k₁; omega)

private theorem original {k : ℕ} {p : Program n k} (h : Keeps a.base p)
    (x : Bits n) (u : Word w n) :
    read p (Fin.castAdd k ∘ u) x = value (x ∘ u) := by
  apply congrArg value
  funext i
  exact (h x ((u i).castAdd 2) _ rfl).trans (seed_keeps .nil a.ctrl x (u i) _ rfl)

theorem first_correct (x : Bits n) : read a.first.program a.first.output x = a.cross x := by
  rw [Result.value_output,first,ripple_add,base_zero,
    original a (keeps_refl _),original a (keeps_refl _)]
  rfl

theorem second_correct (x : Bits n) : read a.second.program a.second.output x = a.other x := by
  have hz : a.first.program.values x (lift (Nat.le_add_right 2 (5*w)) (zeroRef n)) = false :=
    (a.keeps₁ x (zeroRef n) _ rfl).trans (a.base_zero x)
  rw [Result.value_output,second,ripple_add,hz,original a a.keeps₁,original a a.keeps₁]
  rfl

theorem difference (x : Bits n) :
    a.cross x + 2^(w+1) * a.diff.high x = a.diff.low x + a.other x := by
  have h := ripple_sub a.second.program
    (lift (by unfold k₂ k₁; omega : 2 ≤ k₂ w) (zeroRef n))
    (lift (Nat.le_add_right (k₁ w) (5*w)) ∘ a.first.output) a.second.output x
  have keeps : Keeps a.first.program a.second.program := ripple_keeps _ _ _ _ _
  dsimp only at h
  rw [keeps.read,a.keeps₂.use,base_zero,first_correct,second_correct,
    Bool.toNat_false,add_zero] at h
  exact h

theorem order_bit (x : Bits n) :
    a.diff.program.values x a.diff.flag = decide (a.cross x < a.other x) := by
  have d := a.difference x
  have lo : a.diff.low x < 2^(w+1) := value_lt _
  have hi : a.other x < 2^(w+1) := by rw [← second_correct]; exact value_lt _
  unfold Result.high at d
  cases e : a.diff.program.values x a.diff.flag <;>
    simp only [e,Bool.toNat_false,Bool.toNat_true,mul_zero,mul_one] at d <;>
    symm
  · exact decide_eq_false (by omega)
  · exact decide_eq_true (by omega)

theorem distance (x : Bits n) (h : a.other x ≤ a.cross x) :
    a.diff.low x = a.cross x - a.other x := by
  have d := a.difference x
  rw [Result.high,order_bit,decide_eq_false h.not_gt,Bool.toNat_false,mul_zero] at d
  omega

theorem square_correct (x : Bits n) (h : a.other x ≤ a.cross x) :
    a.square.number x = (a.cross x - a.other x)^2 := by
  have hz : a.diff.program.values x (lift (by unfold k₃ k₂ k₁; omega : 2 ≤ k₃ w) (zeroRef n))
      = false := (a.keeps₃.use _ x _).trans (a.base_zero x)
  rw [square,multiply_correct _ _ _ _ _ hz,pow_two,← a.distance x h]
  rfl

def numerator : Word (2*(w+1)) (n+k₄ w) :=
  literal ((zeroRef n).castLE (Nat.add_le_add_left
    ((by unfold k₃ k₂ k₁; omega : 2 ≤ k₃ w).trans (extent_ge _ _ _)) n))
    ((oneRef n).castLE (Nat.add_le_add_left
    ((by unfold k₃ k₂ k₁; omega : 2 ≤ k₃ w).trans (extent_ge _ _ _)) n))
    (2*(w+1)) 1

def denominator : Word (2*(w+1)) (n+k₄ w) :=
  a.square.digits ∘ Fin.cast (two_mul (w+1))

theorem numerator_correct (x : Bits n) : read a.square.program (numerator (n := n) (w := w)) x = 1 :=
  read_literal _ _ _ x ((a.keeps₄ x (zeroRef n) _ rfl).trans (a.base_zero x))
    ((a.keeps₄ x (oneRef n) _ rfl).trans (a.base_one x)) _ _
    (one_lt_pow₀ (by decide) (by omega))

theorem denominator_correct (x : Bits n) (h : a.other x ≤ a.cross x) :
    read a.square.program a.denominator x = (a.cross x - a.other x)^2 :=
  (read_cast _ _ _ _).trans (a.square_correct x h)

theorem square_size (w : ℕ) : k₄ w ≤ 35*(w+1)^2 := by
  apply (extent_le _ _ _).trans
  unfold k₃ k₂ k₁
  nlinarith

end Wires
end Fourier.Staircase.Switch
