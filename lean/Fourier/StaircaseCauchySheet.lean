import Fourier.StaircaseCauchyFormula

/-!
# Parallel fields of the two record bands

A layer reads the same old wires for every output bit. New bits are
appended in a fixed public order. Selectors, constants and saved
input controls can be used again without extra instructions.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

structure Sheet (n : ℕ) (α : Type) where
  size : ℕ
  tape : Program n size
  env : Form.Env α tape

namespace Sheet
variable {n m : ℕ} {α β : Type} (P : Sheet n α)

def read (x : Bits n) := P.env.atBits x

def start (i : Fin n) : Sheet n (Fin n) where
  size := 2
  tape := seed .nil i
  env :=
    { source := fun j => j.castAdd 2
      const := fun b => if b then oneRef n else zeroRef n
      valid := fun x b => by
        cases b
        · exact seed_zero _ _ x
        · exact seed_one _ _ x }

theorem start_read (i : Fin n) (x : Bits n) : (start i).read x = x :=
  funext fun j => Compare.input_value _ _ j

def addInputs : Sheet n (Fin n ⊕ α) :=
  ⟨P.size,P.tape,{ P.env with source := Sum.elim (fun i => i.castAdd P.size) P.env.source }⟩

theorem addInputs_read (x : Bits n) : P.addInputs.read x = Sum.elim x (P.read x) := by
  funext i
  cases i with
  | inl j => exact Compare.input_value _ _ _
  | inr _ => rfl

def patch (e : β ≃ Fin m) (f : β → Form α) (j : ℕ) : Form α :=
  if h : j < m then f (e.symm ⟨j,h⟩) else .lit false

variable (e : β ≃ Fin m) (f : β → Form α)

structure Layer (i : ℕ) where
  size : ℕ
  ge : P.size ≤ size
  bill : ∀ c : ℕ, (∀ j, (f j).gates ≤ c) → size ≤ P.size + i*c
  tape : Program n size
  kept : Keeps P.tape tape
  dest : β → Fin (n+size)
  atBit : ∀ j : β, (e j).val < i → ∀ x, tape.values x (dest j) = (f j).eval (P.read x)

def layer : (i : ℕ) → Layer P e f i
  | 0 => ⟨P.size,le_rfl,by simp,P.tape,keeps_refl _,fun _ => P.env.const false,
      fun _ h => (Nat.not_lt_zero _ h).elim⟩
  | i+1 =>
    let u := layer i
    let w := P.env.move u.tape u.ge u.kept
    let r := (patch e f i).emit u.tape w
    { size := r.last
      ge := u.ge.trans r.ge
      bill := by
        intro c h
        have v : (patch e f i).gates ≤ c := by
          rw [patch]
          split
          · exact h _
          · exact Nat.zero_le _
        rw [Nat.succ_mul,← Nat.add_assoc]
        exact r.price.trans (Nat.add_le_add (u.bill c h) v)
      tape := r.tape
      kept := u.kept.trans r.keeps u.ge
      dest := fun j => if (e j).val = i then r.out else lift r.ge (u.dest j)
      atBit := by
        intro j lt x
        by_cases eq : (e j).val = i
        · rw [if_pos eq,r.correct]
          have a : patch e f i = f j := by
            rw [← eq,patch,dif_pos (e j).isLt,Fin.eta,e.symm_apply_apply]
          rw [a,show w.atBits x = P.read x from P.env.old _ _ _ x]
        · rw [if_neg eq,r.keeps.use]
          exact u.atBit j (by omega) x }

def step : Sheet n β :=
  let r := P.layer e f m
  ⟨r.size,r.tape,{P.env.move r.tape r.ge r.kept with source := r.dest}⟩

theorem step_read (x : Bits n) (j : β) :
    (P.step e f).read x j = (f j).eval (P.read x) := (P.layer e f m).atBit j (e j).isLt x

theorem step_cost (c : ℕ) (h : ∀ j, (f j).gates ≤ c) :
    (P.step e f).size ≤ P.size + m*c := (P.layer e f m).bill c h

def job {r : ℕ} (extract : Fin r → Bool ⊕ α) : Job n r :=
  ⟨P.size,P.tape,Sum.elim P.env.const P.env.source ∘ extract⟩

theorem answer {r : ℕ} (extract : Fin r → Bool ⊕ α) (x : Bits n) (i : Fin r) :
    (P.job extract).program.answer (P.job extract).output x i =
      Sum.elim id (P.read x) (extract i) := by
  change P.tape.values x (Sum.elim P.env.const P.env.source (extract i)) = _
  cases extract i with
  | inl b => exact P.env.valid x b
  | inr _ => rfl

end Sheet
end Compact
end Fourier.Staircase.Cauchy
