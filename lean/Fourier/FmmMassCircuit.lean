import Fourier.BooleanOpen
import Fourier.FmmMassBank

/-!
# One coherent circuit for the integer Cauchy mass array

Open the sorted coordinates, all shared moments and all rounded log
boxes. Write the mass answers, then erase the entire prefix using its
literal inverse. The theorem fixes every output bit on every clean
basis column, including the scratch, for arbitrary XOR targets.
-/

namespace Fourier.Fmm.Integer.MassCircuit
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Shared

variable {a : Plan} {n k h : ℕ} (I : Input a n k) (H : ℕ)

def logs : Circuit (Final.inputSize I H) :=
  (show Circuit (Final.inputSize I H) from onFront (LogBank.cost a) (LogBank.cells a H*LogBank.width a)
    (LogBank.opened I H).openWord) ++ (show Circuit (Final.inputSize I H) from LogBank.circuit I H)

def start (x : Bits n) : Bits (Final.inputSize I H) :=
  Bank.state (LogBank.cost a) (cleanTape (I.scratch H) x)
    (fun (_ : Fin (LogBank.cells a H)) (_ : Fin (LogBank.width a)) => false)

theorem logs_action (x : Bits n) :
    eval (logs I H) (EuclideanSpace.basisFun _ ℂ (start I H x)) =
      EuclideanSpace.basisFun _ ℂ (Final.input I H x) := by
  rw [logs,eval_append]
  have e := onFront_action ((LogBank.opened I H).open_action x) (LogBank.cost a)
    (Bank.flatten (fun (_ : Fin (LogBank.cells a H)) (_ : Fin (LogBank.width a)) => false))
  exact (congrArg (eval (LogBank.circuit I H)) e).trans (LogBank.action I H x)

def wires := Final.inputSize I H + Final.cost a + 2^H*a.R

def before : Circuit (wires I H) := onFront (Final.cost a) (2^H*a.R) (logs I H)

def circuit : Circuit (wires I H) := before I H ++ (show Circuit (wires I H) from Final.circuit I H) ++ reverse (before I H)

def state (x : Bits n) (y : Fin (2^H) → Bits a.R) : Bits (wires I H) :=
  Bank.state (Final.cost a) (start I H x) y

def written (x : Bits n) (y : Fin (2^H) → Bits a.R) :=
  Bank.answer (Final.job I H) (Final.input I H x) y

theorem prepared (x : Bits n) (y : Fin (2^H) → Bits a.R) :
    eval (before I H) (EuclideanSpace.basisFun _ ℂ (state I H x y)) =
      EuclideanSpace.basisFun _ ℂ (Bank.state (Final.cost a) (Final.input I H x) y) :=
  onFront_action (logs_action I H x) _ (Bank.flatten y)

theorem action (x : Bits n) (y : Fin (2^H) → Bits a.R) :
    eval (circuit I H) (EuclideanSpace.basisFun _ ℂ (state I H x y)) =
      EuclideanSpace.basisFun _ ℂ (state I H x (written I H x y)) := by
  rw [circuit,eval_append,eval_append,prepared]
  have e := Bank.clean (Final.job I H) (Final.fit I H) (Final.input I H x) y
  exact (congrArg (eval (reverse (before I H))) e).trans
    (undo_action (prepared I H x (written I H x y)))

theorem clean (x : Bits n) :
    eval (circuit I H) (EuclideanSpace.basisFun _ ℂ (state I H x (fun _ _ => false))) =
      EuclideanSpace.basisFun _ ℂ (state I H x (Final.entries I H x)) :=
  action _ _ _ _

theorem gates :
    (circuit I H).length ≤ 2*(15*I.scratch H +
      LogBank.cells a H*(30*LogBank.cost a + LogBank.width a)) +
      2^H*(30*Final.cost a+a.R) := by
  have hp : (before I H).length ≤ 15*I.scratch H +
      LogBank.cells a H*(30*LogBank.cost a + LogBank.width a) := by
    erw [before,onFront_size,logs,List.length_append,onFront_size]
    exact Nat.add_le_add (LogBank.opened I H).open_size (LogBank.price I H)
  have hf := Final.gates I H
  erw [circuit,List.length_append,List.length_append,reverse_length]
  exact (Nat.add_le_add (Nat.add_le_add hp hf) hp).trans (by omega)

end Fourier.Fmm.Integer.MassCircuit
