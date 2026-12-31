import Fourier.CliffordT

/-!
# Uniform generation of gate lists

A single finite random-access program receives two integers, the size and
the number of error bits. It emits the addresses and opcode of each gate
and halts with the number of wires in register 2. We charge a step at a
word width covering the contents of the registers before and after it.
The instruction set uses only shifts by one, branches, constants, direct
and indirect copies, and output. There is no advice or oracle instruction.
-/

namespace Fourier.Staircase.Machine
open CliffordT

inductive Op where
  | x | h | cx | phase (p : Phase)
  deriving DecidableEq, Repr

abbrev Token := Op × ℕ × ℕ

def token {q : ℕ} : Gate q → Token
  | .x i => (.x, i, 0)
  | .h i => (.h, i, 0)
  | .cx c i _ => (.cx, c, i)
  | .phase i p => (.phase p, i, 0)

inductive Instr where
  | const (dst val : ℕ)
  | copy (dst src : ℕ)
  | load (dst addr : ℕ)
  | store (addr src : ℕ)
  | push (reg : ℕ) (bit : Bool)
  | pop (reg : ℕ)
  | zero (reg target : ℕ)
  | odd (reg target : ℕ)
  | emit (op : Op) (a b : ℕ)
  | halt
  deriving DecidableEq, Repr

abbrev Program := List Instr

structure Config where
  pc : ℕ
  mem : ℕ → ℕ

def initial (n p : ℕ) : Config := ⟨0, fun i => if i = 0 then n else if i = 1 then p else 0⟩

def Config.write (s : Config) (i a : ℕ) : Config :=
  ⟨s.pc + 1, fun j => if j = i then a else s.mem j⟩

def step (P : Program) (s : Config) : Option (Config × List Token) :=
  match P[s.pc]? with
  | some (.const i a) => some (s.write i a, [])
  | some (.copy i j) => some (s.write i (s.mem j), [])
  | some (.load i j) => some (s.write i (s.mem (s.mem j)), [])
  | some (.store i j) => some (s.write (s.mem i) (s.mem j), [])
  | some (.push i b) => some (s.write i (2*s.mem i + b.toNat), [])
  | some (.pop i) => some (s.write i (s.mem i / 2), [])
  | some (.zero i k) => some (⟨if s.mem i = 0 then k else s.pc + 1, s.mem⟩, [])
  | some (.odd i k) => some (⟨if s.mem i % 2 = 1 then k else s.pc + 1, s.mem⟩, [])
  | some (.emit op i j) => some (⟨s.pc + 1, s.mem⟩, [(op, s.mem i, s.mem j)])
  | _ => none

def Fits (b : ℕ) (s : Config) : Prop := ∀ i, s.mem i < 2^b

/-- A finite execution fragment. Charge for operands and addresses even
on instructions that leave the emitted quantum word unchanged. -/
inductive Run (P : Program) : Config → Config → List Token → ℕ → Prop where
  | nil (s) : Run P s s [] 0
  | cons {s u t w ws b k} (next : step P s = some (u,w))
      (before : Fits b s) (after : Fits b u) (tail : Run P u t ws k) :
      Run P s t (w ++ ws) (b + 1 + k)

theorem Run.append {P s u t w ws k l} (a : Run P s u w k) (b : Run P u t ws l) :
    Run P s t (w ++ ws) (k+l) := by
  induction a with
  | nil => simpa using b
  | cons next before after _ ih =>
    rw [List.append_assoc, Nat.add_assoc]
    exact .cons next before after (ih b)

def Stops (P : Program) (s : Config) (q : ℕ) : Prop :=
  P[s.pc]? = some .halt ∧ s.mem 2 = q

def Generates (P : Program) (n p : ℕ) {q : ℕ} (gs : Circuit q) (time : ℕ) : Prop :=
  ∃ t, Run P (initial n p) t (gs.map token) time ∧ Stops P t q

end Fourier.Staircase.Machine
