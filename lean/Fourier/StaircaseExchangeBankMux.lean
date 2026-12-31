import Fourier.StaircaseExchangeBankNeighbors
import Fourier.BooleanRestore

/-!
# Branch selection inside the reversible writer

The branch bit and the alternative answer references are ordinary
inputs. Three Boolean instructions per output suffice. The arithmetic
program can return arbitrary values on a masked branch.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {n d : ℕ}

def selectedJob (J : Boolean.Job n d) (e : Fin n) (alt : Fin d → Fin n) : Boolean.Job n d :=
  let out := selectWord J.program (e.castAdd J.size) d J.output (fun i => (alt i).castAdd J.size)
  ⟨J.size+3*d,out.program,out.digits⟩

theorem selectedValue (J : Boolean.Job n d) (e : Fin n) (alt : Fin d → Fin n) (x : Bits n) :
    (selectedJob J e alt).program.answer (selectedJob J e alt).output x =
      if x e then J.program.answer J.output x else x ∘ alt := by
  funext i
  have h := select_at J.program (e.castAdd J.size) J.output (fun i => (alt i).castAdd J.size) x i
  rw [Compare.input_value,Compare.input_value] at h
  rw [ite_apply]
  exact h

structure Mux {n d : ℕ} (dst : Fin d ↪ Fin n) where
  count : ℕ
  active : Boolean.Job count d
  gate : Fin count
  alt : Fin d → Fin count
  wires : Fin (count+(active.size+3*d)+d) ↪ Fin n
  fixed : ∀ i, wires (Fin.natAdd (count+(active.size+3*d)) i) = dst i

namespace Mux
variable {dst : Fin d ↪ Fin n} (W : Mux dst)

def writer : Writer dst :=
  ⟨W.count,selectedJob W.active W.gate W.alt,W.wires,W.fixed⟩

def clean (x : Bits n) :=
  ∀ i : Fin (W.active.size+3*d), x (W.wires ((Fin.natAdd W.count i).castAdd d)) = false

def selected (x : Bits n) := W.writer.data x W.gate

def arithmetic (x : Bits n) := W.active.program.answer W.active.output (W.writer.data x)
def pass (x : Bits n) := W.writer.data x ∘ W.alt

theorem value (x : Bits n) :
    W.writer.job.program.answer W.writer.job.output (W.writer.data x) =
      if W.selected x then W.arithmetic x else W.pass x :=
  selectedValue W.active W.gate W.alt _

theorem on {x : Bits n} {y : Bits d} (zero : W.clean x) (live : W.selected x = true)
    (answer : W.arithmetic x = y) : W.writer.Result x y :=
  ⟨zero,(W.value x).trans (by rw [live,if_pos rfl];exact answer)⟩

theorem off {x : Bits n} {y : Bits d} (zero : W.clean x) (idle : W.selected x = false)
    (answer : W.pass x = y) : W.writer.Result x y :=
  ⟨zero,(W.value x).trans (by rw [idle,if_neg (by decide)];exact answer)⟩

end Mux
end Fourier.Staircase.Exchange.OpenRun.Padding
