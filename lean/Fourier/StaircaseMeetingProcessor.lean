import Fourier.StaircaseMeetingReversible

/-!
# A common elementary list for the two incident packets

The reversible implementation has the actual port width, including
the sort transcript and all the workspace of the exterior algorithm.
There is no copy of the three short axes left at a crossing.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch Exchange.OpenRun.Padding.Active Cauchy.Cuts
open Strip Rebuild

namespace Adapter

variable {α : Type} {a : FiniteExterior.Plan} {u b m : ℕ}

abbrev windows (a : FiniteExterior.Plan) (h k : ℕ) := 1+(length a h+length a k)

def bill (a : FiniteExterior.Plan) (hd : 0 < a.d) (b u h k : ℕ) :=
  60*(14000*u)+Port.Lists.wires a (2*b) hd+4*Runs.one a+windows a h k

structure Budget (B : Setup b a u) (m : ℕ) : Prop where
  area : Nat.sqrt (2*b) ≤ a.K-1
  rate : a.K*a.D^3 ≤ u
  old : Port.HandOff.count a ≤ m
  new : Port.Lists.wires a (2*b) B.depth ≤ m
  scratch : Port.Lists.wires a (2*b) B.depth+14000*u+Runs.one a ≤ m

variable (B : Setup b a u) (L : Budget B m) (F : Layer α b a) (r : Bool)
    (d : Orientation) (h k : ℕ) (P : Acts B F)

def incident (z : Family F r d h k) : Bits (windows a h k) :=
  let M := F.mid z.val
  Fin.append (fun _ : Fin 1 => F.hit z.val)
    (Fin.append (packet a h b (DiagramWindow.dualSign d) (boxes r M (rowSide F r z.val)))
      (packet a k b d (boxes r M (colSide F r z.val))))

theorem unitCost {α : Type} {n l u c : ℕ} {x : α → Bits n} {y : α → Bits l}
    (A : CanWrite u c x y) (le : c ≤ 14000) :
    CanWrite (14000*u) 1 x y := by
  obtain ⟨J,p,e⟩ := A.weaken le
  exact ⟨J,by rwa [one_mul],e⟩

set_option maxHeartbeats 600000 in
include P in
theorem circuit :
    ∃ C : Circuit (m+windows a h k), C.length ≤ bill a B.depth b u h k ∧
      ∀ z : Family F r d h k,
        eval C (ket (Fin.append (resident L.old (cache B F.mid z.val)) (incident F r d h k z))) =
          ket (Fin.append (Source.pad L.new (F.ready B z.val)) (fun _ => false)) := by
  have program := pair B L.area L.rate F r d h k P
  obtain ⟨C,cost,act⟩ := LocalWord.compile
    (X := fun z : Family F r d h k => cache B F.mid z.val)
    (Y := incident F r d h k) (Z := fun z => F.ready B z.val)
    ((LocalWord.oneFits a).trans L.old) L.new L.scratch
    (unitCost program.1 (by decide)) (unitCost program.2 (by decide))
  exact ⟨C,cost,fun z => by rw [LocalWord.cached];exact act z⟩

def word := (circuit B L F r d h k P).choose

theorem cost : (word B L F r d h k P).length ≤ bill a B.depth b u h k :=
  (circuit B L F r d h k P).choose_spec.1

theorem action (z : Family F r d h k) :
    eval (word B L F r d h k P) (ket (Fin.append
      (resident L.old (cache B F.mid z.val)) (incident F r d h k z))) =
    ket (Fin.append (Source.pad L.new (F.ready B z.val)) (fun _ => false)) :=
  (circuit B L F r d h k P).choose_spec.2 z

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
