import Fourier.StaircaseProfileReset
import Fourier.StaircasePortConvert

/-!
# Two Boolean programs suffice for an exact layout change

On legal pairs either direction computes the missing field from
the retained field. The second oracle runs backwards. The two wire
layouts may place their live fields anywhere in the common space.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Boolean Wire

structure Bridge (m n Q : ℕ) where
  forward : Job m n
  backward : Job n m
  room : n + max forward.size backward.size + m ≤ Q

namespace Bridge
variable {m n Q : ℕ} (B : Bridge m n Q)

def Links (x : Bits m) (y : Bits n) :=
  B.forward.program.answer B.forward.output x = y ∧ B.backward.program.answer B.backward.output y = x

def work := max B.forward.size B.backward.size
def pre (m n k : ℕ) := (Field.identity m).pre (blank (n+k))
def post (m n k : ℕ) := ((Field.identity n).post (blank k)).post (blank m)

theorem pre_layout (k : ℕ) (x : Bits m) :
    (pre m n k).code x = layout k (blank n) x := by
  funext i
  change Fin.append (blank _) x i = _
  cases i using Fin.addCases with
  | right i => exact (Fin.append_right _ _ _).trans (layout_output _ _ i).symm
  | left i =>
    rw [Fin.append_left]
    cases i using Fin.addCases with
    | left i => exact (layout_input (c := k) (blank n) x i).symm
    | right i => exact (layout_zero _ _ _ (by simp) (by simp)).symm

theorem post_layout (k : ℕ) (x : Bits n) :
    (post m n k).code x = layout k x (blank m) := by
  funext i
  change Fin.append (Fin.append x (blank k)) (blank m) i = _
  cases i using Fin.addCases with
  | right i => exact (Fin.append_right _ _ _).trans (layout_output _ _ i).symm
  | left i =>
    rw [Fin.append_left]
    cases i using Fin.addCases with
    | left i => exact (Fin.append_left _ _ _).trans (layout_input _ _ i).symm
    | right i => exact (Fin.append_right _ _ _).trans (layout_zero _ _ _ (by simp) (by simp)).symm

def source := (pre m n B.work).expand B.room
def target := (post m n B.work).expand B.room

theorem source_cost : B.source.cost = 0 := by simp [source,pre]
theorem target_cost : B.target.cost = 0 := by simp [target,post]

def core := Port.Convert.circuit B.forward B.backward
  (le_max_left B.forward.size B.backward.size) (le_max_right B.forward.size B.backward.size)

variable (F : Field m Q) (G : Field n Q)

def gates := F.word B.source ++ ((Pulse.literal B.core).room B.room).gates ++ B.target.word G

def cost := 30*(B.forward.size + B.backward.size) + 4*(m+n)

theorem price : (B.gates F G).length ≤ F.cost + B.cost + G.cost := by
  rw [gates,List.length_append,List.length_append,Pulse.length_room,Pulse.gates_literal]
  apply (Nat.add_le_add (Nat.add_le_add (F.length B.source) (Port.Convert.gates _ _ _ _))
    (B.target.length G)).trans
  rw [source_cost,target_cost,cost]
  omega

theorem action {x : Bits m} {y : Bits n} (link : B.Links x y) :
    eval (B.gates F G) (ket (F.code x)) = ket (G.code y) := by
  have h : eval B.core (ket ((pre m n B.work).code x)) = ket ((post m n B.work).code y) := by
    rw [pre_layout,post_layout]
    exact Port.Convert.clean _ _ _ _ _ _ link.1 link.2
  erw [gates,eval_append,eval_append,Field.acts,source,Field.expand_ket,Pulse.room_eval,h,
    ← Field.expand_ket]
  exact B.target.acts G y

end Bridge
end Fourier.Staircase.Profile
