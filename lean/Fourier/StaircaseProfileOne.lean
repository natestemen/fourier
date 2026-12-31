import Fourier.StaircaseProfileTrays

/-!
# One exact line in the scattered representation
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Trays
open CliffordT CliffordT.Synthesis Sweep Peel Young Young.StripSeed RectangleSchedule
open RectangleSchedule.Geometry Contents DiagramWindow

variable {N p t b q h n : ℕ} {r : ℕ → ℕ} {F : ℕ → YoungDiagram} {g : Geometry}
    {T : Trays N p t b q h n} (K : Routine) {L : Slots n h r} {C : Track b g F n r}
    {tag : Bits q} {large : b ≤ 2*N} (write : T.Writes large tag C)
    {w : Tape.words h (allocation N p t b).d} (clean : L.Clear w)

def sample (L : Slots n h r) (C : Track b g F n r) (tag : Bits q)
    (w : Tape.words h (allocation N p t b).d) (i : ℕ) (hi : i ≤ n) (U : Fill (F i)) :
    State (space N p t b q h) := neutral tag (L.ink C w i hi U)

include write clean in
theorem emit {i : ℕ} (hi : i < n) (X : Fill (F i)) :
    (T.line K L i hi).exactOp (sample L C tag w i hi.le X) =
      ∑ U : Fill (F (i+1)), (vector (C.valid i hi) (C.len hi) X U : ℂ) •
        sample L C tag w (i+1) hi U := by
  obtain ⟨D,safe,lists,start,finish⟩ := write i hi
  rw [line,Pulse.step,Pulse.step,Pulse.literal_at,sample,start]
  have e := (Tape.uniform D tag (g.sign (.row i)) (L.ink C w i hi.le X)
    (Nat.le_succ _) safe K b (L.part i hi) (C.active i hi) lists (L.ready C clean hi X)).trans
      (Diagram.convert (κ := ⟨F i,rfl⟩) (ν := ⟨F (i+1),rfl⟩)
        (C.valid i hi) (C.len hi) X b D tag _ _ (C.size _ hi))
  simp only [core]
  erw [e,Diagram.expanded,map_sum]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [map_smul]
  by_cases nz : vector (C.valid i hi) (C.len hi) X U = 0
  · simp [nz]
  · apply congrArg (_ • ·)
    rw [sample,L.update C w hi (vector_prefix _ _ _ _ nz)]
    apply (eval (T.depleted i hi)).injective
    rw [finish]
    exact LinearIsometryEquiv.apply_symm_apply _ _

def history (L : Slots n h r) (C : Track b g F n r) (tag : Bits q)
    (w : Tape.words h (allocation N p t b).d) (z : Root) (i : ℕ) (hi : i ≤ n) :=
  ∑ U : Fill (F i), g.chainAmp F i z U • sample L C tag w i hi U

include write clean in
theorem next (z : Root) {i : ℕ} (hi : i < n) :
    (T.line K L i hi).exactOp (history L C tag w z i hi.le) =
      history L C tag w z (i+1) hi := by
  have low (j : ℕ) (hj : j ≤ i) : (F 0).card ≤ (F j).card := by
    induction j with
    | zero => rfl
    | succ j ih => exact (ih (by omega)).trans (size_le (C.valid j (by omega)).le)
  have step (U : Fill (F (i+1))) := chain_extend (A := ⟨F i,rfl⟩)
    g F i z U (C.len hi) (C.valid i hi) rfl rfl (low i le_rfl)
  rw [history,history,map_sum]
  simp only [map_smul,emit K write clean hi,step,ColumnInput.extend,Finset.sum_smul,
    Finset.smul_sum,smul_smul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by rw [mul_comm]

end Fourier.Staircase.Profile.Trays
