import Fourier.StaircaseExchangeBankHits

/-!
# A fixed common tag for the projected frontier

Every label gives a complete padded tape. Removing the addressed
vertex and one bit leaves an injective encoding of the exterior
assignment. For an inactive row, the redundant vertex is recovered
from the left neighbor.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks CliffordT

variable {c m q : ℕ} {a b : Frontier} {B : Banks c} {s : Array.Slot}
    {xs : List Array.Slot} {u v : Frame}

def record (B : Banks c) (q m : ℕ) (a : Frontier) (xs : List Array.Slot)
    {g : Geometry} {f : Frontier} {cs : List Cell} (x : g.Cut f cs) : Bits (file m c q) :=
  Fin.append (pending B q xs x.bits) (spine m c q (x.shape ∘ address B a))

def trimmed (B : Banks c) (q m : ℕ) (a : Frontier) (s : Array.Slot) (f : ℕ → YoungDiagram) :
    Bits (spineSize m c q) :=
  Binary.fields fun i : Fin (2*c+q) =>
    if i.val = pin c s then fun _ => false else shape m (f (address B a i.val))

def tag (B : Banks c) (q : ℕ) (a : Frontier) (s : Array.Slot) (xs : List Array.Slot) :
    (w : Tick m u v) → w.Sector → Bits (file m c q)
  | .cell _, z => Fin.append (pending B q xs z.val.val.bits) (trimmed B q m a s z.val.val.shape)
  | .idle _, x => Fin.append (pending B q xs x.bits) (trimmed B q m a s x.shape)

namespace Track
variable (y : Track B q m a xs u)
include y

theorem recover {f g : ℕ → YoungDiagram}
    (same : ∀ i, i < 2*c+q → f (address B a i) = g (address B a i))
    (tail : ∀ i, u.boundary.length ≤ i → f i = g i) : f = g := by
  funext j
  by_cases h : j < (project B a).length
  · obtain ⟨i,hi,rfl⟩ := reaches B a j h
    exact same i (hi.trans_eq y.edgeCount)
  · rw [y.projected] at h
    exact tail _ (le_of_not_gt h)

theorem record_inj : Function.Injective (fun x : u.Key => record B q m a xs x) := by
  intro x z e
  obtain ⟨b,k⟩ := Binary.pieces e
  refine Cut.ext (pending_inj B y.slots y.hits b) (y.recover (fun i hi => ?_)
    (fun i hi => (x.finish i hi).trans (z.finish i hi).symm))
  exact spine_at (fun i => y.bound x _) (fun i => y.bound z _) k i hi

omit y in
theorem visible {f g : ℕ → YoungDiagram} (hf : ∀ i, (f i).card ≤ m)
    (hg : ∀ i, (g i).card ≤ m) (e : trimmed B q m a s f = trimmed B q m a s g)
    (i : ℕ) (hi : i < 2*c+q) (ne : i ≠ pin c s) :
    f (address B a i) = g (address B a i) := by
  have v := congrFun (Binary.fields_inj e) ⟨i,hi⟩
  simp only [if_neg ne] at v
  exact shape_inj (hf _) (hg _) v

end Track

theorem moves {S : Sweep.Site m} (h : Here B s a b (.cell S)) :
    address B a (pin c s) = Spectators.middle S+1 := by
  obtain ⟨p,d,l,e,_⟩ := h.pos
  rw [(h.aligned e).1,e,pin,← l,middle_in,h.hit.1]
  simp

theorem repeated (h : Here B s a b (.idle (m := m) u)) :
    ∃ i < pin c s, address B a (pin c s) = address B a i := by
  obtain ⟨p,d,l,e,_⟩ := h.pos
  refine ⟨p.length,by unfold pin;omega,?_⟩
  rw [e,pin,← l,middle_in,left,h.miss,if_pos rfl,Nat.add_zero]

theorem tag_inj (y : Track B q m a (s::xs) u) {w : Tick m u v}
    (h : Here B s a b w) : Function.Injective (tag B q a s xs w) := by
  have len : xs.length ≤ 2*c*q := (Nat.le_succ _).trans y.slots
  have hits := (y.advance h).hits
  cases w with
  | cell S =>
    intro x z e
    obtain ⟨t,k⟩ := Binary.pieces e
    refine Subtype.ext (Subtype.ext (Spectator.ext (pending_inj B len hits t)
      (y.recover (fun i hi => ?_) (fun i hi => (x.val.val.outside.finish i hi).trans
        (z.val.val.outside.finish i hi).symm))))
    by_cases eq : i = pin c s
    · rw [eq,moves h,x.val.val.blank,z.val.val.blank]
    exact Track.visible (Spectators.small S x) (Spectators.small S z) k i hi eq
  | idle =>
    intro x z e
    obtain ⟨t,k⟩ := Binary.pieces e
    refine Cut.ext (pending_inj B len hits t) (y.recover (fun i hi => ?_)
      (fun i hi => (x.finish i hi).trans (z.finish i hi).symm))
    by_cases eq : i = pin c s
    · obtain ⟨j,hj,rep⟩ := repeated h
      rw [eq,rep]
      exact Track.visible (y.bound x) (y.bound z) k j (by omega) hj.ne
    exact Track.visible (y.bound x) (y.bound z) k i hi eq

end Fourier.Staircase.Exchange.OpenRun.Padding
