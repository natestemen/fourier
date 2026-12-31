import Fourier.StaircaseActiveVertices
import Fourier.StaircasePortJoin

/-!
# Public references for a local exchange adapter

There is one orientation bit per branch, followed by its old address.
The local encoder sees only this bit, the two endpoints and one hit
and midpoint field. The decoder reads the same two endpoints and
the processor. All referenced wires survive each Boolean oracle.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Prefix

variable {m n c q d w k r : ℕ}

def connect (J : Boolean.Job k r) (f : Fin k → Fin n) : Boolean.Job n r where
  size := 0+J.size
  program := (Port.Join.extend .nil f J.program).tape
  output := (Port.Join.extend .nil f J.program).output ∘ J.output

theorem connect_count (J : Boolean.Job k r) (f : Fin k → Fin n) :
    (connect J f).size = J.size := Nat.zero_add _

theorem connect_read (J : Boolean.Job k r) (f : Fin k → Fin n) (x : Bits n) :
    Port.Join.answer (connect J f) x = Port.Join.answer J (x ∘ f) :=
  congrArg (fun y => y ∘ J.output) (Port.Join.evaluate .nil f J.program x)

variable (m n c q d w : ℕ) (s : Array.Slot) (hs : s ∈ Array.order c q)

abbrev addressTape := full m n c q (d+1) w

def sign : Fin (addressTape m n c q d w) :=
  toHeader m n c q (d+1) w (Fin.natAdd (2*c) (Fin.natAdd (vertexSize m)
    (Fin.natAdd 2 ((0 : Fin (d+1)).castAdd w))))

def ends : Fin (side m) → Fin (addressTape m n c q d w) :=
  Fin.cons (α := fun _ => Fin (addressTape m n c q d w)) (sign m n c q d w)
    (Fin.append (neighbor m n c q (d+1) w (pin c s-1))
      (neighbor m n c q (d+1) w (pin c s+1)))

def fieldWire (hs : s ∈ Array.order c q) :=
  (index s hs).target m n (size m c (d+1) w)

def send (hs : s ∈ Array.order c q) :=
  Fin.append (ends m n c q d w s) (fieldWire m n c q d w s hs)

def read := Fin.append (ends m n c q d w s) (firstTarget m n c q (d+1) w)

theorem sign_in : Literal m n c q (d+1) w (sign m n c q d w) := by
  constructor
  · simp only [sign,Inside,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
    omega
  · intro j h
    have e := congrArg Fin.val h
    simp only [sign,aux,toHeader,Fin.val_natAdd,Fin.val_castAdd] at e
    omega

private theorem after_free (j : Fin (file m c q)) :
    Mux.Free (firstTarget m n c q d w) (Fin.natAdd n (Fin.natAdd (size m c d w) j)) := by
  constructor
  · intro i h
    have e := congrArg Fin.val h
    change n + (size m c d w + j.val) = i.val at e
    omega
  · intro i h
    have e := congrArg Fin.val h
    simp only [Fin.val_natAdd] at e
    have := (aux_in m n c q d w i).2
    omega

private theorem neighbor_front (j : ℕ) (i : Fin (vertexSize m)) :
    Mux.Free (firstTarget m n c q d w) (neighbor m n c q d w j i) := by
  unfold neighbor
  split
  · exact after_free _ _ _ _ _ _ _
  · apply Literal.front
    constructor
    · simp only [Inside,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
      omega
    · intro l h
      have t := congrArg Fin.val h
      simp only [aux,toHeader,Fin.val_natAdd,Fin.val_castAdd] at t
      omega

theorem send_free (hs : s ∈ Array.order c q) (i) :
    Mux.Free (firstTarget m n c q (d+1) w) (send m n c q d w s hs i) := by
  cases i using Fin.addCases with
  | right i => rw [send,Fin.append_right];exact after_free _ _ _ _ _ _ _
  | left i =>
    rw [send,Fin.append_left,ends]
    cases i using Fin.cases with
    | zero => rw [Fin.cons_zero];exact (sign_in _ _ _ _ _ _).front
    | succ i =>
      rw [Fin.cons_succ]
      cases i using Fin.addCases <;> first
        | rw [Fin.append_left];exact neighbor_front _ _ _ _ _ _ _ _
        | rw [Fin.append_right];exact neighbor_front _ _ _ _ _ _ _ _

theorem read_free (hs : s ∈ Array.order c q) (i) :
    Mux.Free (lastTarget m n c q (d+1) w s hs) (read m n c q d w s i) := by
  cases i using Fin.addCases with
  | right i =>
    rw [read,Fin.append_right]
    constructor
    · intro j h
      have e := congrArg Fin.val h
      change i.val = n + _ at e
      omega
    · intro j h
      exact (aux_in _ _ _ _ _ _ j).front i h.symm
  | left i =>
    rw [read,Fin.append_left,ends]
    cases i using Fin.cases with
    | zero => rw [Fin.cons_zero];exact Literal.back hs (sign_in _ _ _ _ _ _)
    | succ i =>
      rw [Fin.cons_succ]
      cases i using Fin.addCases with
      | left i =>
        rw [Fin.append_left]
        exact neighbor_in hs (by have := in_range hs;omega) i
      | right i =>
        rw [Fin.append_right]
        exact neighbor_in hs (by omega) i

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
