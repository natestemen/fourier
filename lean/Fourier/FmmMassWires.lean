import Fourier.FmmFinalMass
import Fourier.BooleanClip

/-!
# Wiring the exponential jobs to the computed log bank

The old charge stays in the open prefix, so both its sign and low bit
are available after the independent logarithm oracles finish. The sum
ranges over the exact four-band-per-level enumeration.
-/

namespace Fourier.Fmm.Integer.Final
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.RingTape Shared Expression

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k : ℕ} {S : Strict a X Y} {p : Positions S h}

theorem charge_range (p : Positions S h) (i : Fin (2^h)) : -1 ≤ p.charge i ∧ p.charge i ≤ 1 := by
  by_cases e : i ∈ Set.range p.pos
  · obtain ⟨j,rfl⟩ := e
    rw [p.sign]
    cases j <;> simp [Evaluator.charge]
  · rw [p.pad _ e]; norm_num

theorem charge_fit (p : Positions S h) (i : Fin (2^h)) : Signed.Fits (a.W+1) (p.charge i) := by
  have he := charge_range p i
  have hp : 1 ≤ (2:ℤ)^a.W := one_le_pow₀ (by decide)
  unfold Signed.Fits
  rw [pow_succ]
  omega

theorem charge_exact {I : Input a n k} {x : Bits n} (E : I.Encodes p x) (i : Fin (2^h)) :
    signed a (I.tape.values x ∘ I.charge i) = p.charge i := by
  apply Signed.unique (Signed.range _) (charge_fit p i)
  have e : (read I.tape (I.charge i ∘ Fin.cast (span_eq a).symm) x:ℤ) ≡
      p.charge i [ZMOD 2^(a.W+1+1)] := by
    rw [read_cast,←span_eq]
    exact E.charge i i.isLt
  exact (Signed.residue _).trans e

variable (I : Input a n k) (H : ℕ)

def inputSize := n+I.scratch H + LogBank.cost a + LogBank.cells a H * LogBank.width a

def input (x : Bits n) : Bits (inputSize I H) :=
  Bank.state (LogBank.cost a) ((LogBank.opened I H).values x) (LogBank.entries I H x)

def previous (j : Fin (n+k)) : Fin (inputSize I H) :=
  (lift (n := n) (I.full H).ge j).castLE (by unfold inputSize Input.scratch; omega)

theorem previous_value (x : Bits n) (j : Fin (n+k)) :
    input I H x (previous I H j) = I.tape.values x j :=
  (layout_input (c := LogBank.cost a) ((LogBank.opened I H).values x)
    (Bank.flatten (LogBank.entries I H x)) (lift (n := n) (I.full H).ge j)).trans
      ((I.full_keeps H).use _ x j)

def priorCharge (i : Fin (2^H)) : Word (a.W+1+1) (inputSize I H) :=
  previous I H ∘ I.charge i ∘ Fin.cast (span_eq a).symm

def logRef (i : Fin (2^H)) (b : Band a.d) : Word (magnitude a+1) (inputSize I H) :=
  fun j => Fin.natAdd (n+I.scratch H+LogBank.cost a)
    (finProdFinEquiv (LogBank.index a H (b,i),j))

def env (i : Fin (2^H)) : Env (Option (Band a.d)) (inputSize I H) 0 (magnitude a+1) :=
  ⟨.nil,previous I H I.z,previous I H I.one,
    fun j => j.elim (Signed.extend (priorCharge I H i) (Nat.succ_le_succ (width_ok a).2.1))
      (logRef I H i)⟩

variable {I} {x : Bits n} (E : I.Encodes p x)
include E

theorem prior_value (i : Fin (2^h)) :
    Signed.get .nil (priorCharge I h i) (input I h x) = p.charge i := by
  have e : input I h x ∘ priorCharge I h i =
      (I.tape.values x ∘ I.charge i) ∘ Fin.cast (span_eq a).symm :=
    funext fun j => previous_value I h x (I.charge i (Fin.cast (span_eq a).symm j))
  exact (congrArg Signed.val e).trans (charge_exact E i)

omit E in
private theorem bank_get {N M w : ℕ} (c : ℕ) (v : Bits N) (y : Fin M → Bits (w+1)) (i : Fin M) :
    Signed.get .nil (fun j : Fin (w+1) => (show Fin (N+c+M*(w+1)) from Fin.natAdd (N+c) (finProdFinEquiv (i,j))))
      (Bank.state c v y) = Signed.val (y i) :=
  congrArg Signed.val (show Bank.state c v y ∘
      (fun j : Fin (w+1) => (show Fin (N+c+M*(w+1)) from Fin.natAdd (N+c) (finProdFinEquiv (i,j)))) = y i from
    funext (fun j => Bank.state_right v y i j))

theorem log_value (i : Fin (2^h)) (b : Band a.d) :
    Signed.get .nil (logRef I h i b) (input I h x) =
      logWord S.x S.y a b (p.point i) := by
  exact (bank_get (w := magnitude a) (LogBank.cost a) ((LogBank.opened I h).values x)
    (LogBank.entries I h x) (LogBank.index a h (b,i))).trans (LogBank.exact E b i)

omit E in
private theorem env_of {α : Type} {N u w : ℕ} (v : Bits N) (z o : Fin N)
    (ch : Word (u+1) N) (le : u+1 ≤ w+1) (logs : α → Word (w+1) N)
    (s : Option α → ℤ) (hz : v z = false) (ho : v o = true)
    (hc : Signed.get .nil ch v = s none)
    (hl : ∀ b, Signed.get .nil (logs b) v = s (some b)) :
    (Env.mk .nil z o (fun j => j.elim (Signed.extend ch le) logs) :
      Env (Option α) N 0 (w+1)).Holds v s := by
  refine ⟨hz,ho,?_⟩
  intro j
  cases j with
  | none =>
    refine (Signed.extend_mod (Program.nil (n := N)) v ch le).trans ?_
    rw [hc]
  | some b =>
    rw [←hl]
    exact (Signed.residue _).symm

theorem held (i : Fin (2^h)) :
    (env I h i).Holds (input I h x) (values S (p.point i) (p.charge i)) :=
  env_of (input I h x) (previous I h I.z) (previous I h I.one)
    (priorCharge I h i) (Nat.succ_le_succ (width_ok a).2.1) (logRef I h i)
    (values S (p.point i) (p.charge i)) ((previous_value I h x I.z).trans E.zero)
    ((previous_value I h x I.one).trans E.one) (prior_value E i) (log_value E i)

theorem active (i : Fin (2^h)) :
    (input I h x (priorCharge I h i 0)).toNat = if p.charge i = 0 then 0 else 1 := by
  let y := input I h x
  let v := y ∘ priorCharge I h i
  have h₁ : (y (priorCharge I h i 0)).toNat = Compare.value v % 2 :=
    first_read (Program.nil (n := inputSize I h)) y (priorCharge I h i)
  have h₂ : Signed.val v = p.charge i := prior_value E i
  have h₃ : (2:ℤ) ∣ 2^(a.W+1+1) := dvd_pow_self _ (by omega)
  have e : p.charge i ≡ (Compare.value v:ℤ) [ZMOD 2] :=
    h₂ ▸ Int.ModEq.of_dvd h₃ (Signed.residue v)
  unfold Int.ModEq at e
  have := charge_range p i
  rw [h₁]
  split <;> omega

end Fourier.Fmm.Integer.Final
