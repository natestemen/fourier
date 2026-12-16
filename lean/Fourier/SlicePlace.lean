import Fourier.SliceRestriction
import Fourier.GridCalls

/-!
# Placing a complete small rectangle inside a larger frontier

The offsets translate the two public sets of names. The prefix and
suffix are identical at every step. No local step uses an exterior
matching bit, even when one of its endpoints lies inside the band.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Edge Geometry Chunks
variable {n r q : ℕ} {a b d : Frontier} {cs ds : List Cell} {c : Cell}

structure Place (n r q : ℕ) where
  i : ℕ
  j : ℕ
  pre : Frontier
  post : Frontier
  tail : List Cell
  fit : i + r ≤ n
  start : pre.length = n - (i + r) + j

namespace Place
variable (P : Place n r q)

def edge : Edge → Edge
  | row x => row (P.i + x)
  | col y => col (P.j + y)

def cell (c : Cell) : Cell := (P.i+c.1,P.j+c.2)

theorem cell_inj : Function.Injective P.cell := by
  rintro ⟨x,y⟩ ⟨z,w⟩ e
  simpa [cell] using e

def frame (a : Frontier) : Frontier := P.pre ++ a.map P.edge ++ P.post
def table (cs : List Cell) : List Cell := cs.map P.cell ++ P.tail

theorem at_vertex (h : c.1 < r) : vertex n (P.cell c) = P.pre.length + vertex r c := by
  have := P.fit
  rw [P.start]
  simp only [vertex,cell]
  omega

theorem lift_adj (h : c.1 < r) (adj : Adjacent r c a b) :
    Adjacent n (P.cell c) (P.frame a) (P.frame b) := by
  obtain ⟨x,y,eq,rfl,rfl⟩ := adj
  refine ⟨P.pre ++ x.map P.edge,y.map P.edge ++ P.post,?_,?_,?_⟩
  · rw [P.at_vertex h,← eq,List.length_append,List.length_map,Nat.add_assoc]
  · simp [frame,edge,cell]
  · simp [frame,edge,cell]

theorem lift_path (p : Path r q a cs b) :
    Route n (P.frame a) (cs.map P.cell) (P.frame b) := by
  induction p with
  | nil => exact .nil _
  | cons av adj _ ih => exact .cons (P.lift_adj av.fresh.1 adj) ih

def Valid : Prop :=
  (P.frame (initial r q)).Nodup ∧ (P.table (cells r q)).Nodup

theorem distinct (v : P.Valid) (av : Ready r q a cs) :
    (P.frame a).Nodup ∧ (P.table cs).Nodup := by
  obtain ⟨ds,h,t⟩ := av
  constructor
  · have e := ((t.perm.map P.edge).append_left P.pre).append_right P.post
    exact e.nodup_iff.mp v.1
  · have u := v.2
    rw [table,h,List.map_append,List.append_assoc] at u
    exact u.of_append_right

theorem length (P : Place n r q) (a : Frontier) :
    (P.frame a).length = P.pre.length + a.length + P.post.length := by
  simp only [frame,List.length_append,List.length_map]


end Place
end Fourier.RectangleSchedule.UnitGrid.Slice
