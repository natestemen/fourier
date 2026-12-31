import Fourier.StaircaseCauchyDescriptor
import Fourier.StaircaseCauchyLaunch

/-!
# Layout of a lane shared by the two launches

The execution tag is read only. Empty packets keep the marker of
their original side. Occupied packets erase it on the left and agree
on every bit except for the right rejection flag.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost

abbrev Index (a : Plan) := Fin (g a) ⊕ Fin (a.d+1) ⊕ Fin (a.d+1) ⊕ Fin 5
abbrev Wires (a : Plan) (n : ℕ) := Index a ↪ Fin n

structure Payload (a : Plan) where
  slot : Bits (g a)
  row : Bits (a.d+1)
  col : Bits (a.d+1)
  enabled : Bool
  left : Bool
  reject : Bool

namespace Wires
variable {a : Plan} {n : ℕ} (w : Wires a n)

def desc : Fin (g a) ↪ Fin n := ⟨fun i => w (.inl i),fun _ _ e => Sum.inl.inj (w.injective e)⟩
def row : Fin (a.d+1) ↪ Fin n := ⟨fun i => w (.inr (.inl i)),fun _ _ e =>
  Sum.inl.inj (Sum.inr.inj (w.injective e))⟩
def col : Fin (a.d+1) ↪ Fin n := ⟨fun i => w (.inr (.inr (.inl i))),fun _ _ e =>
  Sum.inl.inj (Sum.inr.inj (Sum.inr.inj (w.injective e)))⟩
def status (i : Fin 5) : Fin n := w (.inr (.inr (.inr i)))
abbrev run := w.status 0
abbrev enable := w.status 1
abbrev marker := w.status 2
abbrev target := w.status 3
abbrev zero := w.status 4

theorem distinct {i j : Fin 5} (ne : i ≠ j) : w.status i ≠ w.status j :=
  w.injective.ne (by simpa using ne)

def route (right : Bool) : Route n a.d (g a) where
  addr := w.desc
  source := if right then w.col else w.row
  partner := if right then w.row else w.col
  enabled := w.enable
  noAddr := by intros; cases right <;> exact w.injective.ne (by simp)
  noSource := by intros; cases right <;> exact w.injective.ne (by simp)
  noEnable := by intros; cases right <;> exact w.injective.ne (by simp)

def selection (right : Bool) : Fmm.Offer.Selection n a.d (g a) where
  addr := w.desc
  row := w.row
  col := w.col
  enabled := if right then w.enable else w.zero
  target := w.target
  noAddr := by intros; exact w.injective.ne (by simp)
  noRow := by intros; exact w.injective.ne (by simp)
  noCol := by intros; exact w.injective.ne (by simp)
  noEnable := by cases right <;> exact w.distinct (by decide)

theorem free (right : Bool) : Arm.Free (a := a) (w.route right) w.run where
  tag := w.distinct (by decide)
  addr := fun _ => w.injective.ne (by simp)
  source := by intros; cases right <;> exact w.injective.ne (by simp)

def field (x : Payload a) : Index a → Bool :=
  Sum.elim x.slot (Sum.elim x.row (Sum.elim x.col ![true,x.enabled,x.left,x.reject,false]))

def pack (x : Payload a) : Bits n := Function.extend w (field x) (fun _ => false)

theorem read (x : Payload a) (i : Index a) : w.pack x (w i) = field x i :=
  w.injective.extend_apply _ _ _

theorem outside (x : Payload a) (j : Fin n) (h : ¬∃ i, w i = j) : w.pack x j = false :=
  Function.extend_apply' _ _ _ h

@[simp] theorem rd_desc (x : Payload a) (j : Fin (g a)) : w.pack x (w.desc j) = x.slot j :=
  w.read _ (.inl j)
@[simp] theorem rd_row (x : Payload a) (j : Fin (a.d+1)) : w.pack x (w.row j) = x.row j :=
  w.read _ (.inr (.inl j))
@[simp] theorem rd_col (x : Payload a) (j : Fin (a.d+1)) : w.pack x (w.col j) = x.col j :=
  w.read _ (.inr (.inr (.inl j)))
@[simp] theorem rd_run (x : Payload a) : w.pack x w.run = true :=
  w.read _ (.inr (.inr (.inr 0)))
@[simp] theorem rd_en (x : Payload a) : w.pack x w.enable = x.enabled :=
  w.read _ (.inr (.inr (.inr 1)))
@[simp] theorem rd_marker (x : Payload a) : w.pack x w.marker = x.left :=
  w.read _ (.inr (.inr (.inr 2)))
@[simp] theorem rd_target (x : Payload a) : w.pack x w.target = x.reject :=
  w.read _ (.inr (.inr (.inr 3)))
@[simp] theorem rd_zero (x : Payload a) : w.pack x w.zero = false :=
  w.read _ (.inr (.inr (.inr 4)))

theorem injective_pack : Function.Injective w.pack := by
  intro x y e
  have h (j : Fin n) := congrFun e j
  have d : x.slot = y.slot := funext fun j => by simpa using h (w.desc j)
  have r : x.row = y.row := funext fun j => by simpa using h (w.row j)
  have c : x.col = y.col := funext fun j => by simpa using h (w.col j)
  have b : x.enabled = y.enabled := by simpa using h w.enable
  have l : x.left = y.left := by simpa using h w.marker
  have t : x.reject = y.reject := by simpa using h w.target
  cases x; cases y
  simp_all only

end Wires
end Fourier.Staircase.Cauchy
