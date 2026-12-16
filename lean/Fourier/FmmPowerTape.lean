import Fourier.FmmWireParts

/-!
# Streaming all signed source powers

Multiplication by the local offset needs only a short multiplier:
for a scale 2^t, form the odd word 2*(coordinate mod 2^t)+1, multiply
by it, then subtract a t-bit left shift of the original accumulator.
All low W+2 bits agree for either sign. Each new power costs O((d+1)W)
Boolean steps and all earlier powers remain accessible as references.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare
variable {n k w u : ℕ}

theorem cut_mod (P : Program n k) (x : Bits n) (a : Word (w+u) (n+k)) :
    (read P (lowPart a) x : ℤ) ≡ (read P a x : ℤ) [ZMOD 2^w] := by
  rw [low_read,Int.natCast_emod,Nat.cast_pow,Nat.cast_ofNat]
  unfold Int.ModEq
  rw [Int.emod_emod]

theorem sub_mod (P : Program n k) (x : Bits n) (z : Fin (n+k)) (hz : P.values x z = false)
    (a b : Word w (n+k)) :
    ((ripple true P z w a b).low x : ℤ) ≡
      (read P a x:ℤ) - read P b x [ZMOD 2^w] := by
  let t := ripple true P z w a b
  have he : (read P a x:ℤ) + 2^w * t.high x = (t.low x:ℤ) + read P b x := by
    have h := ripple_sub P z a b x
    simp only [hz,Bool.toNat_false,add_zero] at h
    exact_mod_cast h
  rw [Int.modEq_iff_dvd]
  refine ⟨-(t.high x:ℤ),?_⟩
  change (read P a x:ℤ) - read P b x - t.low x = _
  linear_combination he

end Fourier.CliffordT.Boolean.Arithmetic

namespace Fourier.Fmm.Shared
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
variable {n k d w : ℕ}

def mulEnd (k w t : ℕ) := extent k w (t+1) + 5*w

theorem mul_ge (k w t : ℕ) : k ≤ mulEnd k w t :=
  (extent_ge _ _ _).trans (Nat.le_add_right _ _)

theorem mul_cost (k w t : ℕ) :
    mulEnd k w t ≤ k + (t+1)*(w+5*(w+(t+1))) + 5*w :=
  Nat.add_le_add_right (extent_le _ _ _) _

variable (b : Band d) (P : Program n k) (z one : Fin (n+k))
  (a : Word d (n+k)) (v : Word w (n+k))

def increment : Result n (mulEnd k w b.1) w :=
  let u := push one (lowPart (chopped a b.1.isLt.le))
  let q := multiply P z v (b.1.val+1) u
  let h := extent_ge k w (b.1.val+1)
  ripple true q.program (lift h z) w (lowPart q.digits)
    (lowPart (shift (lift h z) b.1.val (lift h ∘ v)))

theorem increment_keeps : Keeps P (increment b P z one a v).program :=
  (multiply_keeps P z v (push one (lowPart (chopped a b.1.isLt.le)))).trans
    (ripple_keeps _ _ _ _ _) (extent_ge _ _ _)

theorem increment_correct (x : Bits n) (hz : P.values x z = false)
    (ho : P.values x one = true) :
    ((increment b P z one a v).low x:ℤ) ≡
      (read P v x:ℤ) * b.localOffset (read P a x) [ZMOD 2^w] := by
  let u := push one (lowPart (chopped a b.1.isLt.le))
  let q := multiply P z v (b.1.val+1) u
  let h := extent_ge k w (b.1.val+1)
  let r := shift (lift h z) b.1.val (lift h ∘ v)
  have keep : Keeps P q.program := multiply_keeps _ _ _ _
  have hz' := (keep.use h x z).trans hz
  have hm : read q.program q.digits x = read P v x * (1+2*(read P a x % b.scale)) := by
    refine (multiply_correct P z v u x hz).trans ?_
    rw [show u = push one _ from rfl,read_push,chopped_low,ho]
    rfl
  have hs : read q.program r x = b.scale * read P v x := by
    rw [show r = shift _ _ _ from rfl,read_shift _ _ _ hz',keep.read]
    rfl
  refine (sub_mod q.program x (lift h z) hz' (lowPart q.digits) (lowPart r)).trans ?_
  refine ((cut_mod q.program x q.digits).sub (cut_mod q.program x r)).trans ?_
  rw [hm,hs,Band.localOffset]
  push_cast
  apply congrArg (fun a : ℤ => a % 2^w)
  ring

def ladderEnd (w t : ℕ) : ℕ → ℕ → ℕ
  | 0,k => k
  | r+1,k => mulEnd (ladderEnd w t r k) w t

theorem ladder_ge (w t r k : ℕ) : k ≤ ladderEnd w t r k := by
  induction r with
  | zero => exact le_rfl
  | succ r ih => exact ih.trans (mul_ge _ _ _)

theorem ladder_price (w t r k : ℕ) :
    ladderEnd w t r k ≤ k + r*((t+1)*(w+5*(w+(t+1)))+5*w) := by
  induction r with
  | zero => simp [ladderEnd]
  | succ r ih =>
    rw [ladderEnd,Nat.succ_mul]
    exact (mul_cost _ _ _).trans (by omega)

def powersFrame : (r : ℕ) → Arithmetic.Frame n (ladderEnd w b.1 r k) w
  | 0 => ⟨P,fun _ => v⟩
  | r+1 =>
    let q := powersFrame r
    let h := ladder_ge w b.1 r k
    let e := mul_ge (ladderEnd w b.1 r k) w b.1
    let t := increment b q.tape (lift h z) (lift h one) (lift h ∘ a) (q.reg r)
    ⟨t.program,fun j => if j = r+1 then t.digits else lift e ∘ q.reg j⟩

theorem powers_keeps (r : ℕ) : Keeps P (powersFrame b P z one a v r).tape := by
  induction r with
  | zero => exact keeps_refl _
  | succ r ih =>
    rw [powersFrame]
    exact ih.trans (increment_keeps _ _ _ _ _ _) (ladder_ge _ _ _ _)

theorem powers_correct (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true)
    {charge : ℤ} (hc : (read P v x:ℤ) ≡ charge [ZMOD 2^w]) {j r : ℕ} (hj : j ≤ r) :
    ((powersFrame b P z one a v r).number x j:ℤ) ≡
      charge * b.localOffset (read P a x)^j [ZMOD 2^w] := by
  induction r generalizing j with
  | zero =>
    rw [show j = 0 by omega,pow_zero,mul_one]
    exact hc
  | succ r ih =>
    let q := powersFrame b P z one a v r
    let h := ladder_ge w b.1 r k
    let e := mul_ge (ladderEnd w b.1 r k) w b.1
    let t := increment b q.tape (lift h z) (lift h one) (lift h ∘ a) (q.reg r)
    have keep : Keeps P q.tape := powers_keeps _ _ _ _ _ _ _
    have step : Keeps q.tape t.program := increment_keeps _ _ _ _ _ _
    change (read t.program (if j = r+1 then t.digits else lift e ∘ q.reg j) x:ℤ) ≡ _ [ZMOD 2^w]
    by_cases eq : j = r+1
    · subst j
      rw [if_pos rfl,pow_succ,←mul_assoc]
      refine (increment_correct b q.tape (lift h z) (lift h one) (lift h ∘ a) (q.reg r) x
        ((keep.use h x z).trans hz) ((keep.use h x one).trans ho)).trans ?_
      rw [keep.read]
      exact (ih (j := r) le_rfl).mul (Int.ModEq.refl _)
    · rw [if_neg eq,step.read]
      exact ih (by omega)

end Fourier.Fmm.Shared
