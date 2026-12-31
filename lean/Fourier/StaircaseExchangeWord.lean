import Fourier.StaircaseExchangeStage

/-!
# Nested Clifford words for local exchange work

A slot's recursive invocations are charged separately. The local
program includes both the primary and active slot words, placements
of the exact padded pending circuits, and all four open rectangles.
In particular the two cuts pay twice for the secondary word.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream Primary

variable {η : Type} {n b m d : ℕ}

structure OpenWord (η : Type) (n b m : ℕ) where
  stage : Stage n
  left : Array.Slot → Circuit n
  right : Array.Slot → Circuit n
  packet : Pending.Packet η n (slots b m) (steps b m)

def OpenWord.word (o : OpenWord η n b m) :=
  Array.sandwich o.left o.right (o.stage.program (fun _ => [])) o.packet

structure OpenWord.Prices (o : OpenWord η n b m) (d : ℕ) : Prop where
  active : o.stage.Prices b m d (activeCount b) 0
  left : ∀ i ∈ Array.order (slots b m) (steps b m), (o.left i).length ≤ ambient m*d
  right : ∀ i ∈ Array.order (slots b m) (steps b m), (o.right i).length ≤ ambient m*d

def openCap (b m d : ℕ) :=
  (activeCount b*cutWidth b m + 22*M*b + 4*bits b m*ambient m)*d + (pending b m).length

theorem OpenWord.gates {o : OpenWord η n b m} (a : o.Prices d) :
    o.word.length ≤ openCap b m d := by
  apply (Array.sandwich_cost (active := o.stage.program (fun _ => [])) o.packet
    a.left a.right).trans
  rw [openCap,pending,Pending.word_cost,bits]
  apply (Nat.add_le_add_right (Nat.add_le_add_left (o.stage.active_cost a.active) _) _).trans
  exact le_of_eq (by ring)

structure Program (η : Type) (n b m : ℕ) where
  stage : Stage n
  tie : Job → OpenWord η n b m

def Program.word (o : Program η n b m) :=
  o.stage.program (fun t => (o.tie t).word)

structure Program.Prices (o : Program η n b m) (d : ℕ) : Prop where
  primary : o.stage.Prices b m d (count b) 2
  cuts : ∀ t ∈ Budget.cuts o.stage.events, (o.tie t).Prices d

def units (b m : ℕ) := volume b m + 66*M*b

theorem Program.gates {o : Program η n b m} (a : o.Prices d) (unit : 1 ≤ d) :
    o.word.length ≤ units b m*d := by
  apply (o.stage.program_cost (cut := fun t => (o.tie t).word) a.primary
    (fun t ht => OpenWord.gates (a.cuts t ht))).trans
  have extra := Nat.le_mul_of_pos_right (2*(pending b m).length) unit
  unfold units openCap volume regular
  linarith only [extra]

def fullFactor : ℝ := factor + 66*(M:ℝ)

theorem unit_bound (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) :
    (units b m : ℝ) ≤ fullFactor*(call b m).work := by
  rw [units,fullFactor,add_mul]
  push_cast
  exact add_le_add (volume_bound big wide dense)
    (mul_le_mul_of_nonneg_left (work_lower big wide) (by positivity))

end Fourier.Staircase.Exchange.Budget
