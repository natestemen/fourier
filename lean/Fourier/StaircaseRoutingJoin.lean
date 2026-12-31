import Fourier.StaircaseRoutingNetwork
import Fourier.BooleanGather
import Fourier.BooleanSigned

/-!
# A clean Clifford+T gather selected by the requests

Enter each occurrence as a source with a positive weight, and each bank
name as a query. Sort the bank using the complemented sums, highest first.
Repeated occurrences then request a single copy of their common record.
The weights at a leaf can instead encode the desired operand order.
-/

namespace Fourier.Staircase.Routing.Join
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Arithmetic.Gather

variable {n k h d b r : ℕ} (B : Gather.Bank n k h d b)

/-- The source weights associated with one bank name, before modular reduction. -/
def priority (x : Bits n) (i : Fin (2^h)) : ℕ :=
  ∑ j : Fin (2^h), if B.tape.values x ∘ B.source j = B.tape.values x ∘ B.request i
    then read B.tape (B.val j) x else 0

def askBits (B : Gather.Bank n k h d b) : Word (2^h*b) (n+Gather.Bank.last h d b k) :=
  fun j =>
    let p := finProdFinEquiv.symm j
    B.result.reg (ask p.1) p.2

def size (h d b k : ℕ) := Gather.Bank.last h d b k + 2^h*b

def keys : Arithmetic.Frame n (size h d b k) b :=
  let t := Signed.toggle B.result.tape (lift (Gather.Bank.ge h d b k) B.one) (2^h*b)
    (askBits B)
  ⟨t.program,fun i j => if hi : i < 2^h then t.digits (finProdFinEquiv (⟨i,hi⟩,j))
    else lift ((Gather.Bank.ge h d b k).trans (Nat.le_add_right _ _)) B.z⟩

def zeroBit : Fin (n+size h d b k) :=
  lift ((Gather.Bank.ge h d b k).trans (Nat.le_add_right _ _)) B.z

theorem keys_zero (x : Bits n) (hz : B.tape.values x B.z = false) :
    (keys B).tape.values x (zeroBit B) = false := by
  have hk : Keeps B.tape (keys B).tape :=
    B.keeps.trans (Signed.toggle_keeps _ _ _) (Gather.Bank.ge _ _ _ _)
  exact (hk.use _ x B.z).trans hz

theorem key_priority (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) :
    Frame.key id ((keys B).bits x i.val) + ↑(priority B x i % 2^b) + 1 = (2:ℤ)^b := by
  have keyEq : (keys B).bits x i.val = fun j => !(B.result.bits x (ask i) j) := by
    funext j
    simp only [keys,Frame.bits,Function.comp_apply,dif_pos i.isLt]
    erw [Signed.toggle_at]
    simp [B.keeps.use,ho,askBits]
  rw [keyEq,Frame.key,Function.comp_id]
  have eq : B.result.number x (ask i) = priority B x i % 2^b := B.query x hz ho i
  rw [←eq,Frame.number]
  exact_mod_cast Signed.complement (B.result.bits x (ask i))

def scratch (h d b k : ℕ) :=
  finish b b (Comparator.sort h id) (size h d b k)

def trace : Trace n (scratch h d b k) :=
  capture id (Comparator.sort h id) (keys B) (zeroBit B)

def move (r : ℕ) := (trace B).circuit (2^h) r

def route (x : Bits n) : Equiv.Perm ℕ := (trace B).route x

theorem support : Comparator.Supported id (2^h) ((trace B).switches.map Prod.snd) := by
  erw [trace,capture_net id (Comparator.sort h id) (keys B) (zeroBit B)]
  exact Comparator.sort_support _ _

theorem forward (x : Bits n) (y : ℕ → Bits r) :
    eval (move B r)
      (EuclideanSpace.basisFun _ ℂ (layout (scratch h d b k) x (pack (2^h) y))) =
      EuclideanSpace.basisFun _ ℂ
        (layout (scratch h d b k) x (pack (2^h) (y ∘ route B x))) :=
  (trace B).basis (support B) x y

/-- The payloads may have changed in the intervening computation. -/
theorem restore (x : Bits n) (y : ℕ → Bits r) :
    eval (CliffordT.reverse (move B r))
      (EuclideanSpace.basisFun _ ℂ
        (layout (scratch h d b k) x (pack (2^h) (y ∘ route B x)))) =
      EuclideanSpace.basisFun _ ℂ (layout (scratch h d b k) x (pack (2^h) y)) := by
  rw [eval_reverse,← forward]
  exact (eval _).symm_apply_apply _

theorem route_eq (x : Bits n) (hz : B.tape.values x B.z = false) :
    route B x = Comparator.route (Frame.key id) (Comparator.sort h id) ((keys B).bits x) :=
  capture_route _ _ _ _ x (keys_zero B x hz)

theorem route_lt (x : Bits n) (hz : B.tape.values x B.z = false) (i : ℕ) :
    route B x i < 2^h ↔ i < 2^h := by
  rw [route_eq B x hz]
  exact Comparator.route_lt_iff _ _ (Comparator.sort_support _ _) _

theorem sorted (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true)
    (fit : ∀ i, priority B x i < 2^b)
    {i j : ℕ} (hij : i < j) (hj : j < 2^h) :
    priority B x ⟨route B x j, (route_lt B x hz j).mpr hj⟩ ≤
      priority B x ⟨route B x i,(route_lt B x hz i).mpr (hij.trans hj)⟩ := by
  have hs := Comparator.sort_sorted (Frame.key (d := b) id) h Function.injective_id
    ((keys B).bits x) i j hij hj
  rw [Comparator.routed,Comparator.routed,← route_eq B x hz] at hs
  have ei := key_priority B x hz ho ⟨route B x i,(route_lt B x hz i).mpr (hij.trans hj)⟩
  have ej := key_priority B x hz ho ⟨route B x j,(route_lt B x hz j).mpr hj⟩
  rw [Nat.mod_eq_of_lt (fit _)] at ei ej
  simp only [id_eq] at hs
  change priority B x _ ≤ priority B x _
  apply Int.ofNat_le.mp
  linarith only [ei,ej,hs]

theorem scratch_bound (h d b k : ℕ) :
    scratch h d b k ≤ k + 62*2^h*(h+1)^2*(d+b+1) := by
  have hi := Gather.Bank.price h d b k
  have hj := Nat.mul_le_mul_right (5*b+6*b) (Comparator.sort_price h id)
  have h₁ := Nat.mul_le_mul_left (2^h*b) (Nat.one_le_pow 2 (h+1) (by omega))
  have h₂ := Nat.mul_le_mul_left (2^h*b) (Nat.pow_le_pow_left (Nat.le_succ h) 2)
  rw [scratch,finish_eq,size]
  linarith only [hi,hj,h₁,h₂,Nat.zero_le (2^h*(h+1)^2*d),Nat.zero_le (2^h*(h+1)^2)]

theorem gates (r : ℕ) :
    (move B r).length ≤ 30*k + 1900*2^h*(h+1)^2*(d+b+r+1) := by
  have hg := (trace B).gates (support B) r
  have hlen := congrArg List.length (capture_net id (Comparator.sort h id) (keys B) (zeroBit B))
  rw [List.length_map] at hlen
  change (trace B).switches.length = _ at hlen
  rw [hlen] at hg
  have hs := scratch_bound h d b k
  have hc := Nat.mul_le_mul_right (17*r) (Comparator.sort_price h id)
  have h₁ := Nat.mul_le_mul_left (2^h*r) (Nat.pow_le_pow_left (Nat.le_succ h) 2)
  unfold move
  linarith only [hg,hs,hc,h₁,Nat.zero_le (2^h*(h+1)^2*r),Nat.zero_le (2^h*(h+1)^2*d),
    Nat.zero_le (2^h*(h+1)^2*b),Nat.zero_le (2^h*(h+1)^2)]

end Fourier.Staircase.Routing.Join
