import Fourier.StaircaseProfileScan

/-!
# Active-slot controls from the compressed cut code

One-based box coordinates make the first row code nonzero exactly
at addresses strictly below the cardinality of the stored change.
All control wires are determined by public capacities and bounds.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor.Sensor
open CliffordT CliffordT.Boolean.Compare Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks.Binary

variable {b r q s : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}
    (cap : Store.count g a ≤ 2*b) (i : Fin a.length)
    (small : g.capacity (a.get i) ≤ s)

def slot (j : Fin (g.capacity (a.get i))) : Fin (2*b) :=
  (finSigmaFinEquiv (n := fun k => g.capacity (a.get k)) ⟨i,j⟩).castLE cap

def digit (j : Fin (g.capacity (a.get i))) (u : Fin (sizeBits b)) : Fin (tagWidth b) :=
  (Fin.natAdd (bitReserve b) (finProdFinEquiv (slot cap i j,u.castAdd (sizeBits b)))).castAdd _

def instrument (small : g.capacity (a.get i) ≤ s) : Counter (sizeBits b) (tagWidth b) s where
  width := g.capacity (a.get i)
  fits := small
  read j := digit cap i j

variable (x : g.Cut a cs) (m : Bits (b*sizeBits b))

theorem read (j : Fin (g.capacity (a.get i))) :
    Fin.append (Store.code b (bitReserve b) x) m ∘ digit cap i j =
      number b (Store.position (Store.change x i.val) j.val).1 := by
  funext u
  have ok : (slot cap i j).val < Store.count g a :=
    (finSigmaFinEquiv (n := fun k => g.capacity (a.get k)) ⟨i,j⟩).isLt
  erw [Function.comp_apply,digit,Fin.append_left,Store.code,Fin.append_right,array,field_at,
    dif_pos ok,RectangleSchedule.UnitGrid.Chunks.Binary.pair,Fin.append_left]
  simp only [slot,Fin.val_castLE,Fin.eta,Store.boxes,Function.comp_apply,Equiv.symm_apply_apply]
  rfl

theorem reports (ready : Ready r q a cs) (fit : g.rank q ≤ b) :
    (instrument cap i small).Reports (Fin.append (Store.code b (bitReserve b) x) m)
      (Store.change x i.val).card := by
  refine ⟨Store.change_cap x i,?_⟩
  intro j
  let d := (Store.position (Store.change x i.val) j.val).1
  have h : d < 2^sizeBits b := by
    refine (Store.change_fit ready fit x i.val j.val).1.trans_lt ?_
    rw [sizeBits,pow_add]
    have := Layout.ceilLog_cover (b+1)
    omega
  change 0 < value (_ ∘ digit cap i j) ↔ _
  erw [read cap i x m j,number,Digit.binary_value _ _ h]
  dsimp only [d,Store.position]
  split <;> next z => simp [z]

end Fourier.Staircase.Profile.Factor.Sensor
