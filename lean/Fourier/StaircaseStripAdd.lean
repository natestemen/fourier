import Fourier.StaircaseStripPrefix

/-!
# Accumulating the contribution of one sorted record

The sign bit selects a pole, the prefix test selects the subtree, and
the full unsigned product restores the square residue. All arithmetic
widths depend only on the public plan.
-/

namespace Fourier.Staircase.Peel.Deposit
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Fmm

variable {n k w d : ℕ}

def e₁ (k d : ℕ) := Test.endAt k d + 1
def e₂ (k d w : ℕ) := extent (e₁ k d) w d
def e₃ (k d w : ℕ) := e₂ k d w + (w+d)
def endAt (k d w : ℕ) := e₃ k d w + 5*(w+d)

theorem ge₁ : k ≤ e₁ k d := (Test.ge k d).trans (Nat.le_succ _)
theorem ge₂ : k ≤ e₂ k d w := ge₁.trans (extent_ge _ _ _)
theorem ge₃ : k ≤ e₃ k d w := ge₂.trans (Nat.le_add_right _ _)
theorem ge : k ≤ endAt k d w := ge₃.trans (Nat.le_add_right _ _)

theorem size : endAt k d w ≤ k + 32*(w+d+1)^2 := by
  have t : e₂ k d w ≤ e₁ k d + d*(w+5*(w+d)) := extent_le _ _ _
  unfold endAt e₃ e₁ Test.endAt at *
  nlinarith

variable (P : Program n k) (z sign : Fin (n+k)) (u v : Word d (n+k))
    (m : Word w (n+k)) (b : ℕ)

def enabled : Program n (e₁ k d) :=
  (Test.same P z (Test.above z u b) (Test.above z v b)).snoc
    (.and (lift (Test.ge _ _) sign) (Test.flag _ _ _))

def bit (n k d : ℕ) : Fin (n+e₁ k d) := Fin.last (n+Test.endAt k d)

theorem holds : Keeps P (enabled P z sign u v b) :=
  (Test.keeps _ _ _ _).trans (keeps_snoc _ _) (Test.ge _ _)

theorem active (x : Bits n) (hz : P.values x z = false) :
    (enabled P z sign u v b).values x (bit n k d) = true ↔
      P.values x sign = true ∧
      Rect.high b (P.values x ∘ u) = Rect.high b (P.values x ∘ v) := by
  let a := Test.above z u b
  let t := Test.above z v b
  have eq : (enabled P z sign u v b).values x (bit n k d) =
      (P.values x sign && (Test.same P z a t).values x (Test.flag _ _ _)) :=
    (Program.values_new (Test.same P z a t)
      (.and (lift (Test.ge _ _) sign) (Test.flag _ _ _)) x).trans
      (congrArg (· && _) ((Test.keeps P z a t).use _ x sign))
  rw [eq,Bool.and_eq_true,Test.correct _ _ _ _ x hz]
  dsimp only [a,t]
  rw [Test.at_above _ _ _ x hz,Test.at_above _ _ _ x hz]

def times : Bundle n (e₂ k d w) (w+d) :=
  multiply (enabled P z sign u v b) (lift ge₁ z) (lift ge₁ ∘ m) d (lift ge₁ ∘ u)

theorem times_keeps : Keeps P (times P z sign u v m b).program :=
  (holds P z sign u v b).trans (multiply_keeps _ _ _ _) ge₁

def term : Bundle n (e₃ k d w) (w+d) :=
  let t := times P z sign u v m b
  mask t.program (lift (extent_ge (e₁ k d) w d) (bit n k d)) _ t.digits

theorem term_keeps : Keeps P (term P z sign u v m b).program :=
  (times_keeps P z sign u v m b).trans (mask_keeps _ _ _) ge₂

def payload (s : Bool) (A B : Bits d) (x : Bits w) (b : ℕ) : ℕ :=
  if s = true ∧ Rect.high b A = Rect.high b B then value x * value A else 0

theorem contribution (x : Bits n) (hz : P.values x z = false) :
    (term P z sign u v m b).number x =
      payload (P.values x sign) (P.values x ∘ u) (P.values x ∘ v) (P.values x ∘ m) b := by
  let p := enabled P z sign u v b
  let t := times P z sign u v m b
  have keep : Keeps P p := holds _ _ _ _ _ _
  have tt : Keeps p t.program := multiply_keeps _ _ _ _
  have e : t.number x = read P m x * read P u x := by
    refine (multiply_correct p (lift ge₁ z) (lift ge₁ ∘ m) (lift ge₁ ∘ u) x
      ((keep.use ge₁ x z).trans hz)).trans ?_
    rw [keep.read,keep.read]
  refine (mask_correct t.program (lift (extent_ge (e₁ k d) w d) (bit n k d)) t.digits x).trans ?_
  rw [tt.use,← Bundle.number,e,payload]
  simp only [← active P z sign u v b x hz]
  change _ * (p.values x (bit n k d)).toNat =
    if p.values x (bit n k d) = true then read P m x * read P u x else 0
  cases p.values x (bit n k d) <;> simp

variable (acc : Word (w+d) (n+k))

def step : Result n (endAt k d w) (w+d) :=
  let a := term P z sign u v m b
  ripple false a.program (lift ge₃ z) _ (lift ge₃ ∘ acc) a.digits

theorem keeps : Keeps P (step P z sign u v m b acc).program :=
  (term_keeps P z sign u v m b).trans (ripple_keeps _ _ _ _ _) ge₃

theorem correct (x : Bits n) (hz : P.values x z = false) :
    (step P z sign u v m b acc).low x ≡
      read P acc x + payload (P.values x sign) (P.values x ∘ u) (P.values x ∘ v)
        (P.values x ∘ m) b [MOD 2^(w+d)] := by
  let a := term P z sign u v m b
  have h := term_keeps P z sign u v m b
  refine (ripple_mod a.program (lift ge₃ z) (lift ge₃ ∘ acc) a.digits x).trans ?_
  have he : a.number x = _ := contribution P z sign u v m b x hz
  unfold Bundle.number at he
  rw [h.read,h.use,hz,he]
  simp
  exact Nat.ModEq.refl _

end Fourier.Staircase.Peel.Deposit
