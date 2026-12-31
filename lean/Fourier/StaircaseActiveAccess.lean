import Fourier.StaircaseActiveLayer

/-!
# Reconstruction from the two neighbors

The forward and inverse tapes can have different widths. These
computations read the sign and the two unchanged neighboring shape
records by exactly the same convention on either side.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Layer
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

variable {α : Type} {m u : ℕ} {a : Plan} (F : Layer α m a) (B : Setup m a u)

structure Access (X : Input α) : Prop where
  room : Room X m
  capacity : X.cap = 6*ambient m
  width : X.width = a.d
  reads : Reads X.data F.header

def oldAccess : F.Access (F.front B) :=
  ⟨B.room _ _,rfl,rfl,(F.reads F.body).1⟩

def newAccess : F.Access (F.back B) :=
  ⟨B.room _ _,rfl,rfl,(F.reads (F.ready B)).1⟩

namespace Access
variable {F} {X : Input α} (H : F.Access X)

include H
theorem sign : ∃ j, ∀ z, X.data z j = Port.vertical (F.sign z) := by
  exact Reads.head (y := fun z => Port.vertical (F.sign z))
    (z := fun z => Fin.append (shape m (F.prior z)) (shape m (F.later z))) H.reads

theorem both : Reads X.data (fun z => Fin.append (shape m (F.prior z)) (shape m (F.later z))) :=
  Reads.tail (y := fun z => Port.vertical (F.sign z)) H.reads

def prior : Axes X m F.R := Axes.oriented H.room F.prior F.priorFit H.both.left F.sign H.sign
def later : Axes X m F.S := Axes.oriented H.room F.later F.laterFit H.both.right F.sign H.sign

def left : X.Has F.left :=
  columns H.room H.prior H.later F.legal B.slots (H.capacity.symm ▸ B.more)
    (H.capacity.symm ▸ B.capacity) (fun z => B.normal (F.S z) (F.sBound z)) F.leftCap

def right : X.Has F.right :=
  rows H.room H.prior H.later F.legal B.slots (H.capacity.symm ▸ B.more)
    (H.capacity.symm ▸ B.capacity) (fun z => B.normal (F.R z) (F.rBound z)) F.rightCap

def lists : X.Emits (F.banks B) :=
  let size : a.K-1 ≤ X.cap :=
    (Nat.le_succ _).trans (by rw [H.capacity];exact B.more)
  let sign := X.wire (fun z (_ : Fin 1) => Port.vertical (F.sign z))
    (fun _ => .inl (by obtain ⟨j,h⟩ := H.sign;exact ⟨j,fun z => (h z).symm⟩))
  let before := H.prior.profile H.room H.width size
    (fun z => B.normal _ (F.rBound z)) (fun z => (B.normal _ (F.rBound z)).describes rfl)
  let after := H.later.profile H.room H.width size
    (fun z => B.normal _ (F.sBound z)) (fun z => (B.normal _ (F.sBound z)).describes rfl)
  sign.append (before.append after)

end Access

theorem fieldRead : Reads (F.front B).data F.body := (F.reads F.body).2

theorem starRead : ∃ j, ∀ z, (F.front B).data z j = F.hit z :=
  Reads.head (y := F.hit) (z := fun z => shape m (F.mid z)) (F.fieldRead B)

def middle : Axes (F.front B) m F.M :=
  Axes.oriented (F.oldAccess B).room F.mid F.midFit
    (Reads.tail (y := F.hit) (F.fieldRead B)) F.sign (F.oldAccess B).sign

def free : (F.back B).Has (fun z i => (F.mask z i).toNat) :=
  (F.back B).flags F.mask B.capacity
    (listed a (2*m) B.depth (banks := F.banks B) (F.reads (F.ready B)).2)

def leftMap : Dictionary (F.back B) F.left F.mask :=
  ⟨(F.newAccess B).left B,fun z => (column_order _ (F.leftCap z)).once,F.free B⟩

def rightMap : Dictionary (F.back B) F.right F.mask :=
  ⟨(F.newAccess B).right B,fun z => (row_order _ (F.rightCap z)).once,F.free B⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Layer
