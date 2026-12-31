import Fourier.StaircaseProfileLocalStock
import Fourier.StaircaseProfileSensor

/-!
# The actual bit addresses of one strip

Only the slots of this edge enter the interval formulas. Read both
coordinates, discard the zero padding, subtract one, and apply the
orientation. The result is exactly the support used by the sampler.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.LocalRows
open CliffordT CliffordT.Boolean.Compare Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks.Binary
open Finset YoungDiagram Strip

variable {b n r q : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

abbrev width (b : ℕ) := sizeBits b + sizeBits b

def coordinates (b : ℕ) (y : Bits (width b)) : Cell :=
  (value (y ∘ Fin.castAdd (sizeBits b)), value (y ∘ Fin.natAdd (sizeBits b)))

theorem decode (cell : Cell) (fits : RectangleSchedule.UnitGrid.Chunks.Binary.Fits b cell) :
    coordinates b (RectangleSchedule.UnitGrid.Chunks.Binary.pair b cell) = cell := by
  have lim : b < 2^sizeBits b := by
    rw [sizeBits,pow_add]
    have := Fourier.Layout.ceilLog_cover (b+1)
    omega
  have l : RectangleSchedule.UnitGrid.Chunks.Binary.pair b cell ∘ Fin.castAdd (sizeBits b) =
      number b cell.1 := by funext i; exact Fin.append_left _ _ _
  have h : RectangleSchedule.UnitGrid.Chunks.Binary.pair b cell ∘ Fin.natAdd (sizeBits b) =
      number b cell.2 := by funext i; exact Fin.append_right _ _ _
  rw [coordinates,l,h,number,number,Digit.binary_value _ _ (fits.1.trans_lt lim),
    Digit.binary_value _ _ (fits.2.trans_lt lim)]

variable (cap : Store.count g a ≤ 2*b) (i : Fin a.length)

def wires (j : Fin (g.capacity (a.get i))) (u : Fin (width b)) : Fin (storeSize b) :=
  Fin.natAdd (bitReserve b) (finProdFinEquiv (Factor.Sensor.slot cap i j,u))

def boxes (w : Bits (storeSize b)) : Fin (g.capacity (a.get i)) → Cell :=
  fun j => coordinates b (w ∘ wires cap i j)

def unpad (C : Fin n → Cell) : Finset Cell :=
  (univ.filter (fun j => 0 < (C j).1)).image (fun j => ((C j).1-1,(C j).2-1))

def recover (w : Bits (storeSize b)) := unpad (boxes cap i w)

variable (ready : Ready r q a cs) (fit : g.rank q ≤ b) (x : g.Cut a cs)

include ready fit in
theorem read (j : Fin (g.capacity (a.get i))) :
    boxes cap i (Store.code b (bitReserve b) x) j = Store.position (Store.change x i.val) j.val := by
  unfold boxes
  refine Eq.trans (congrArg (coordinates b) ?_)
    (decode _ (Store.change_fit ready fit x i.val j.val))
  funext u
  have ok : (Factor.Sensor.slot cap i j).val < Store.count g a :=
    (finSigmaFinEquiv (n := fun k => g.capacity (a.get k)) ⟨i,j⟩).isLt
  erw [Function.comp_apply,wires,Store.code,Fin.append_right,array,field_at,dif_pos ok]
  simp only [Factor.Sensor.slot,Fin.val_castLE,Fin.eta,Store.boxes,Function.comp_apply,
    Equiv.symm_apply_apply]
  rfl

include ready fit in
theorem recover_eq :
    recover cap i (Store.code b (bitReserve b) x) = Store.change x i.val := by
  ext c
  rw [recover,unpad,mem_image,Store.listed _ (Store.change_cap x i)]
  constructor
  · rintro ⟨j,h,rfl⟩
    have e := (mem_filter.mp h).2
    rw [read cap i ready fit x] at e
    refine ⟨j,?_⟩
    rw [read cap i ready fit x]
    rw [Store.position] at e ⊢
    split at e
    · next hj => rw [dif_pos hj];rfl
    · exact False.elim (Nat.not_lt_zero _ e)
  · rintro ⟨j,h⟩
    exact ⟨j,mem_filter.mpr ⟨mem_univ _,by rw [read cap i ready fit x,h];simp⟩,
      by rw [read cap i ready fit x,h];simp⟩

end Fourier.Staircase.Profile.LocalRows
