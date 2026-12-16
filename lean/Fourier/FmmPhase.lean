import Fourier.DigitSequence

/-!
# The gap phase on a computed control

The target bit need not be zero. The phase acts on both outcomes of
the transduction and tapes are reversed exactly, preserving the
relative sign on coherent superpositions of descriptors.
-/

namespace Fourier.Fmm.Phase
open CliffordT CliffordT.Boolean CliffordT.Rotation
variable {n k : ℕ} (P : Program n k) (o : Fin (n+k))

def word : Circuit (n+k+1) :=
  prepare P ++ [.phase o.castSucc .z] ++ reverse (prepare P)

theorem length : (word P o).length = 2*P.cost+1 := by
  simp only [word,List.length_append,List.length_cons,List.length_nil,reverse_length,
    prepare_length]
  omega

theorem inverse : reverse (word P o) = word P o := by
  rw [word,reverse_append,reverse_append,reverse_reverse,List.append_assoc]
  rfl

noncomputable section

theorem action (w : Bits (n+k)) (ψ : State (n+k+1)) :
    pair w (eval (word P o) ψ) =
      if opened P w o then -pair w ψ else pair w ψ := by
  rw [word,eval_append,pair_unprepare,eval_append,eval_cons,eval_nil]
  have phase (v : Bits (n+k)) (φ : State (n+k+1)) :
      pair v ((Gate.phase o.castSucc .z).unitary φ) =
      if v o then -pair v φ else pair v φ := by
    ext b
    cases e : v o <;> simp [Gate.apply,Gate.raw,Gate.diag,Gate.off,CliffordT.Phase.value,e]
  rw [phase,pair_prepare]

theorem fresh_action (x : Bits n) (ψ : State (n+k+1)) :
    pair (fresh k x) (eval (word P o) ψ) =
      if P.values x o then -pair (fresh k x) ψ else pair (fresh k x) ψ := by
  rw [action,opened_fresh]

theorem clean (ψ : State (n+k+1)) (h : Clean n k ψ) : Clean n k (eval (word P o) ψ) := by
  intro w hw
  rw [action,h w hw]
  simp

theorem block : Digit.Block n k (word P o) (eval (word P o)) 0 (30*k+1) := by
  refine ⟨?_,by simp,clean P o,?_,clean P o⟩
  · rw [length]
    have := P.cost_le
    omega
  · rw [inverse]; exact clean P o

end
end Fourier.Fmm.Phase
