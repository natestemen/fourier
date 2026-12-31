import Fourier.StaircasePortConvert

/-!
# Loading a selected field by a Boolean computation

The embedding chooses arbitrary input and scratch wires. The
destination, in contrast, is fixed by the physical format. Only
the Boolean values and clean scratch bits are tested on each
legal input. Reversible evaluation and the complete cleanup are
proved at the circuit level.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open CliffordT CliffordT.Boolean Exterior.Batch

structure Writer {d n : ℕ} (dst : Fin d ↪ Fin n) where
  count : ℕ
  job : Job count d
  wires : Fin (count+job.size+d) ↪ Fin n
  fixed : ∀ i, wires (Fin.natAdd (count+job.size) i) = dst i

namespace Writer
variable {d n : ℕ} {dst : Fin d ↪ Fin n} (W : Writer dst)

def circuit := CliffordT.place W.wires (Port.Convert.oracle W.job le_rfl)

theorem gates : W.circuit.length ≤ 30*W.job.size+d := by
  rw [circuit,place_length]
  exact Program.oracle_gates_le _ _ _

def data (x : Bits n) : Bits W.count :=
  fun i => x (W.wires ((i.castAdd W.job.size).castAdd d))

def Result (x : Bits n) (o : Bits d) :=
  (∀ i : Fin W.job.size, x (W.wires ((Fin.natAdd W.count i).castAdd d)) = false) ∧
    W.job.program.answer W.job.output (W.data x) = o

private theorem self (x : Bits n) (o : Bits d) (h : W.Result x o) :
    x ∘ W.wires = Boolean.layout W.job.size (W.data x) (x ∘ dst) := by
  funext i
  cases i using Fin.addCases with
  | right i =>
    rw [Function.comp_apply,W.fixed]
    exact (layout_output (c := W.job.size) (W.data x) (x ∘ dst) i).symm
  | left i =>
    cases i using Fin.addCases with
    | left j => exact (layout_input (c := W.job.size) (W.data x) (x ∘ dst) j).symm
    | right j =>
      exact (h.1 j).trans (layout_zero _ _ _ (by simp) (by simp)).symm

private theorem away (i : Fin (W.count+W.job.size)) : ¬ ∃ j, dst j = W.wires (i.castAdd d) := by
  rintro ⟨j,e⟩
  rw [← W.fixed] at e
  have f := congrArg Fin.val (W.wires.injective e)
  simp only [Fin.val_castAdd,Fin.val_natAdd] at f
  omega

theorem run {x y : Bits n} (result : W.Result x (y ∘ dst))
    (zero : x ∘ dst = fun _ => false) (off : SameOutside dst x y) :
    eval W.circuit (ket x) = ket y := by
  apply place_basis
  · intro j hj
    exact off j (fun ⟨i,e⟩ => hj ⟨_,(W.fixed i).trans e⟩)
  have data : W.data y = W.data x :=
    funext (fun j => (off _ (W.away (j.castAdd _))).symm)
  have final : W.Result y (y ∘ dst) :=
    ⟨fun i => (off _ (W.away (Fin.natAdd _ i))).symm.trans (result.1 i),
      data.symm ▸ result.2⟩
  rw [W.self x _ result,W.self y _ final,data,zero]
  exact Port.Convert.action W.job le_rfl _ _ result.2

end Writer
end Fourier.Staircase.Exchange.OpenRun.Padding
