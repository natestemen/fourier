import Fourier.StaircaseEndCharge

/-!
# The live field of the compact cut on the shared bank

Only the live coordinates of the incoming and outgoing records are
charged to a change of format. The blank suffix of the processor
never participates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry Sweep Sweep.Mobile
open Sweep.Mobile.MeetingEdge Strip CliffordT Equiv

variable {b N p t n m r q h d : ℕ} {g : Geometry} {f : Frontier} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q} (I : Install m h R) (T : Port.Lists.Format N p t b)

def sourceField (fit : h ≤ d) : Wire.Field h d where
  code := Source.pad fit
  loc := Source.wires fit
  atLoc := Source.pad_wire fit
  elsewhere := by
    intro x i away
    have ge : h ≤ i.val := le_of_not_gt fun lt => away ⟨⟨i.val,lt⟩,rfl⟩
    rw [Source.pad_outside fit _ _ ge,Source.pad_outside fit _ _ ge]

theorem source_cost (fit : h ≤ d) : (sourceField fit).cost = 0 := by
  have eq : Source.pad fit (blank _) = blank _ := by
    funext i
    rw [Source.pad]
    split <;> rfl
  change Wire.ones (Source.pad fit (blank _)) = 0
  rw [eq,Wire.ones_blank]

abbrev Conversion (m h : ℕ) (R : Shelf (allocation N p t b) b r q) :=
  Bridge (h+R.width) (storeSize b) (Site.fullSize b m)

variable (D : Conversion m h R) (π : Perm (Fin (storeSize b)))

def applyTo : Circuit (Site.fullSize b m) :=
  D.gates (sourceField I.wires) (rename (Wire.suppliedField b m) π.symm)

theorem apply_cost : (applyTo I D π).length ≤ D.cost := by
  apply (D.price _ _).trans
  erw [source_cost,rename_cost,Wire.supplied_cost,zero_add,add_zero]

theorem applied (w : Bits (h+R.width)) (z : Bits (storeSize b))
    (link : D.Links w (z ∘ π)) :
    eval (applyTo I D π) (ket (Source.pad I.wires w)) = ket (Sweep.pad b m z) := by
  have ok := D.action (sourceField I.wires) (rename (Wire.suppliedField b m) π.symm) link
  have cancel : (z ∘ π) ∘ π.symm = z := by funext i; simp
  unfold rename at ok
  simp only [cancel] at ok
  exact ok

theorem applied_state (x : g.Cut f cs → ℂ)
    (link : ∀ y : g.Cut f cs, D.Links (R.atVertex I.script.fit T 0 y)
      (Store.code b (bitReserve b) y ∘ π)) :
    eval (applyTo I D π) (I.state T x) = recorded b m x := by
  rw [I.expand,recorded,map_sum]
  apply Finset.sum_congr rfl
  intro y _
  rw [map_smul]
  exact congrArg (_ • ·) (applied I D π _ _ (link y))

end Fourier.Staircase.Profile.EdgeScan.Reserve
