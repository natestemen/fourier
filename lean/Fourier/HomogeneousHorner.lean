import Fourier.IntegerRatio

/-!
# Homogeneous Horner evaluation with shared powers

A single linear-size expression computes a sum of coefficients times
u^i v^(m-1-i). At each step the accumulated prefix is multiplied by v
and the next coefficient uses the current power of u. Lexical binding
prevents re-evaluation of that power in the next step.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.RingTape.Term
open Finset
variable {α : Type}

def add (x y : Term α) := op .add x y
def sub (x y : Term α) := op .sub x y
def mul (x y : Term α) := op .mul x y

@[simp] theorem eval_add (s : α → ℤ) (x y : Term α) :
    (add x y).eval s = x.eval s + y.eval s := rfl
@[simp] theorem eval_sub (s : α → ℤ) (x y : Term α) :
    (sub x y).eval s = x.eval s - y.eval s := rfl
@[simp] theorem eval_mul (s : α → ℤ) (x y : Term α) :
    (mul x y).eval s = x.eval s * y.eval s := rfl

def power (u : Term α) : ℕ → Term α
  | 0 => lit 1
  | m+1 => mul (power u m) u

theorem power_eval (s : α → ℤ) (u : Term α) (m : ℕ) :
    (power u m).eval s = u.eval s ^ m := by
  induction m with
  | zero => simp [power,eval]
  | succ m ih => rw [power,eval_mul,ih,pow_succ]

theorem power_ops (u : Term α) (m : ℕ) : (power u m).ops = m*(u.ops+1) := by
  induction m with
  | zero => simp [power,ops]
  | succ m ih => rw [power,mul,ops,ih]; ring

def up (t : Term α) := t.rename some

theorem up_eval (x : ℤ) (s : α → ℤ) (t : Term α) :
    (up t).eval (fun i => i.elim x s) = t.eval s := by
  rw [up,rename_eval]
  rfl

theorem up_ops (t : Term α) : (up t).ops = t.ops := rename_ops t _

def chain {α : Type} : ℕ → Term α → Term α → (ℕ → Term α) → Term α → Term α → Term α
  | 0,_,_,_,acc,_ => acc
  | m+1,u,v,c,acc,t =>
    bind t (chain m (up u) (up v) (fun i => up (c (i+1)))
      (add (mul (up acc) (up v)) (mul (up (c 0)) (var none)))
      (mul (var none) (up u)))

theorem chain_ops (m : ℕ) (u v : Term α) (c : ℕ → Term α) (acc t : Term α) {L : ℕ}
    (hc : ∀ i < m, (c i).ops ≤ L) :
    (chain m u v c acc t).ops ≤ acc.ops + t.ops + m*(u.ops+v.ops+L+4) := by
  induction m generalizing α with
  | zero => simp [chain]
  | succ m ih =>
    rw [chain,ops,Nat.succ_mul]
    have hu := ih (up u) (up v) (fun i => up (c (i+1)))
      (add (mul (up acc) (up v)) (mul (up (c 0)) (var none)))
      (mul (var none) (up u)) (fun i hi => by rw [up_ops]; exact hc _ (by omega))
    simp only [add,mul,ops,up_ops] at hu ⊢
    have := hc 0 (by omega)
    omega

theorem chain_eval (m : ℕ) (u v : Term α) (c : ℕ → Term α) (acc t : Term α) (s : α → ℤ) :
    (chain m u v c acc t).eval s = acc.eval s * v.eval s ^ m +
      t.eval s * ∑ i ∈ range m, (c i).eval s * u.eval s ^ i * v.eval s ^ (m-1-i) := by
  induction m generalizing α with
  | zero => simp [chain]
  | succ m ih =>
    rw [chain,eval,ih,Finset.sum_range_succ' (fun i =>
      (c i).eval s * u.eval s ^ i * v.eval s ^ (m+1-1-i)) m]
    simp only [eval_add,eval_mul,up_eval,show ∀ x : ℤ, (var (α := Option α) none).eval
      (fun i => i.elim x s) = x from fun _ => rfl,Nat.add_sub_cancel,Nat.sub_zero,pow_zero]
    have e : (∑ i ∈ range m, (c (i+1)).eval s * u.eval s ^ (i+1) * v.eval s ^ (m-(i+1))) =
        u.eval s * ∑ i ∈ range m, (c (i+1)).eval s * u.eval s ^ i * v.eval s ^ (m-1-i) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl ?_
      intro i _
      rw [show m-(i+1) = m-1-i by omega,pow_succ]
      ring
    rw [e,pow_succ]
    ring

def homogeneous (m : ℕ) (u v : Term α) (c : ℕ → Term α) := chain m u v c (lit 0) (lit 1)

theorem homogeneous_eval (m : ℕ) (u v : Term α) (c : ℕ → Term α) (s : α → ℤ) :
    (homogeneous m u v c).eval s =
      ∑ i ∈ range m, (c i).eval s * u.eval s ^ i * v.eval s ^ (m-1-i) := by
  rw [homogeneous,chain_eval]
  simp [eval]

theorem homogeneous_ops (m : ℕ) (u v : Term α) (c : ℕ → Term α) {L : ℕ}
    (hc : ∀ i < m, (c i).ops ≤ L) :
    (homogeneous m u v c).ops ≤ m*(u.ops+v.ops+L+4) := by
  simpa [ops] using chain_ops m u v c (lit 0) (lit 1) hc

end Fourier.CliffordT.Boolean.Arithmetic.RingTape.Term
