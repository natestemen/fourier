import Fourier.GridRoute
import Fourier.SingletonAnyCarrier
import Fourier.SingletonWaiting

/-!
# The same saved file at all geometric cuts

The branch variable is never redrawn. At a cut the amplitude with a
given file equals the partial transform on just that branch of the
original save. Consequently it carries every prescribed chunk seed,
even at a frontier that depends on the file itself.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Contents.Reading.Bank Young Strip Layout Carrier.Circuit Arbitrary

variable {n b : ℕ} {a d : Frontier} {cs ds es : List Cell}

def actions (b : ℕ) (s : Orientation) (av : Reachable n a cs) :
    Family (amount (b := b) n) ((grid s).Cut a cs) :=
  fun i => (interval n i).anyCarrier (axis i) s av

theorem valid (s : Orientation) (av : Reachable n a cs) (i : Key b) :
    Law (actions b s av i) := (interval n i).anyCarrier_law _ _ _

theorem commute (b : ℕ) (s : Orientation) (av : Reachable n a cs) :
    Independent (actions b s av) := by
  intro p q ne f g v
  obtain ⟨z,rfl⟩ := (anyCut s av).surjective v
  simp only [actions,Slots.anyCarrier_at]
  apply congrArg (anyCut s av)
  by_cases eq : p.1 = q.1
  · have ax : axis p = axis q := by simp [axis,eq]
    have neq : p.2 ≠ q.2 := fun e => ne (Prod.ext eq e)
    rw [ax,← Axis.translate_mul,← Axis.translate_mul]
    rcases lt_or_gt_of_ne neq with lt|gt
    · rw [separated lt f g]
    · rw [separated gt g f]
  unfold axis
  cases h : p.1 <;> cases k : q.1 <;> simp [h,k] at eq
  all_goals simp [Axis.translate_col,Axis.translate_row,mul_assoc]

theorem move (s : Orientation) (av : Reachable n a cs) (p : Route n a ds d)
    (e : cs.Perm (ds ++ es)) (i : Key b) :
    Across (actions b s av i) (actions b s (av.after p e) i) (transfer s av p e).toLinearMap :=
  (interval n i).any_natural_transfer _ _ av p e

def branch (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ) (m : Record n b) :=
  store b (actions b s av) (keys b) (anyCut s av v) m

theorem prepared (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ)
    (m : Record n b) (i : Key b) :
    Prepared b (actions b s av i) (m i) (branch s av v m) :=
  store_prepared b (valid s av) (commute b s av) (keys b) (once b) _ m i (all_keys i)

theorem branch_transfer (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ)
    (m : Record n b) (p : Route n a ds d) (e : cs.Perm (ds ++ es)) :
    transfer s av p e (branch s av v m) = branch s (av.after p e) v m := by
  have h := store_across b (valid s av) (move s av p e) (keys b) (anyCut s av v)
  rw [LinearEquiv.coe_coe,transfer_apply] at h
  exact congrFun h.symm m

theorem relist_across (s : Orientation) (av : Reachable n a cs) (e : cs.Perm ds) (i : Key b) :
    Across (actions b s av i) (actions b s (av.relist e) i) (wire s a e).toLinearMap := by
  intro g v
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  simp only [actions,LinearEquiv.coe_coe,Slots.anyCarrier_at,← anyCut_relist s av e]

theorem branch_relist (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ)
    (m : Record n b) (e : cs.Perm ds) :
    wire s a e (branch s av v m) = branch s (av.relist e) v m := by
  have h := store_across b (valid s av) (relist_across s av e) (keys b) (anyCut s av v)
  rw [LinearEquiv.coe_coe,← anyCut_relist s av e] at h
  exact congrFun h.symm m

theorem branch_clear (b : ℕ) (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ) :
    clear b (actions b s av) (keys b) (branch s av v (b := b)) =
      put (blank _) (anyCut s av v) :=
  store_clear b (valid s av) _ _

def meeting (p : Pair (Address b) (Address b)) : Meeting (Key b) b :=
  let i := p.1.name
  let j := p.2.name
  let h := i.2 ≤ j.2
  ⟨⟨(false,i.1),i.2,if h then .horizontal else .vertical⟩,
   ⟨(true,j.1),j.2,if h then .vertical else .horizontal⟩,by simp⟩

theorem opposite (p : Pair (Address b) (Address b)) :
    (meeting p).left.sign = DiagramWindow.dualSign (meeting p).right.sign := by
  simp only [meeting]
  split <;> rfl

end Fourier.RectangleSchedule.UnitGrid.Chunks
