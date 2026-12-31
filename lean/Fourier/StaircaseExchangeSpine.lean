import Fourier.StaircaseExchangeAxes
import Fourier.StaircaseSweepSite

/-!
# Cut and spectator tapes at the ambient square-root scale

A crossing replaces one interior vertex and consumes one pending
bit. The spectator address omits exactly that vertex. All other
shape records remain at their original positions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks CliffordT

def spineSize (m c q : ℕ) := (2*c+q)*vertexSize m
def file (m c q : ℕ) := 2*c*q+spineSize m c q

def spine (m c q : ℕ) (f : ℕ → YoungDiagram) : Bits (spineSize m c q) :=
  Binary.fields fun i : Fin (2*c+q) => shape m (f i.val)

variable {m c q r : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

theorem spine_at {x y : ℕ → YoungDiagram} (hx : ∀ i, (x i).card ≤ m)
    (hy : ∀ i, (y i).card ≤ m) (e : spine m c q x = spine m c q y)
    (i : ℕ) (hi : i < 2*c+q) : x i = y i :=
  shape_inj (hx i) (hy i) (congrFun (Binary.fields_inj e) ⟨i,hi⟩)

def record (m c q : ℕ) (x : g.Cut a cs) : Bits (file m c q) :=
  Fin.append (Sweep.Store.pending (2*c*q) x.bits) (spine m c q x.shape)

theorem record_inj (pending : cs.length ≤ 2*c*q) (length : a.length ≤ 2*c+q)
    (bound : ∀ x : g.Cut a cs, ∀ i, (x.shape i).card ≤ m) :
    Function.Injective (record (g := g) (a := a) (cs := cs) m c q) := by
  intro x y eq
  obtain ⟨b,e⟩ := Binary.pieces eq
  refine Cut.ext (Sweep.Store.pending_inj pending b) (funext fun i => ?_)
  by_cases h : i < a.length
  · exact spine_at (bound x) (bound y) e i (h.trans_le length)
  · rw [x.finish i (by omega),y.finish i (by omega)]

namespace Spectators
variable (S : Sweep.Site m)

abbrev middle := vertex S.rows S.cell-1

def cleared (c q : ℕ) (f : ℕ → YoungDiagram) : Bits (spineSize m c q) :=
  Binary.fields fun i : Fin (2*c+q) =>
    if i.val = middle S+1 then fun _ => false else shape m (f i.val)

def tags (c q : ℕ) (z : S.Live) : Bits (file m c q) :=
  Fin.append (Sweep.Store.pending (2*c*q) z.val.val.bits)
    (cleared S c q z.val.val.shape)

theorem small (z : S.Live) (i : ℕ) : (z.val.val.shape i).card ≤ m := by
  let x := S.crossing.incoming ⟨z.val,z.property.some⟩
  have h (j : ℕ) := (x.rank_bound S.ready j).trans S.cap
  by_cases e : i = middle S+1
  · rw [e,z.val.val.blank,← x.start]
    exact h 0
  have vis : x.shape i = z.val.val.shape i := Function.update_of_ne e _ _
  rw [← vis]
  exact h i

theorem tags_inj (pending : S.todo.length ≤ 2*c*q) (length : S.src.length ≤ 2*c+q) :
    Function.Injective (tags S c q) := by
  intro x y eq
  obtain ⟨b,e⟩ := Binary.pieces eq
  refine Subtype.ext (Subtype.ext (Spectator.ext (Sweep.Store.pending_inj pending b)
    (funext fun i => ?_)))
  by_cases h : i < S.src.length
  · by_cases blank : i = middle S+1
    · rw [blank,x.val.val.blank,y.val.val.blank]
    have same := congrFun (Binary.fields_inj e) ⟨i,h.trans_le length⟩
    simp only [if_neg blank] at same
    exact shape_inj (small S x i) (small S y i) same
  · rw [x.val.val.outside.finish _ (by omega),y.val.val.outside.finish _ (by omega)]

end Spectators
end Fourier.Staircase.Exchange.OpenRun
