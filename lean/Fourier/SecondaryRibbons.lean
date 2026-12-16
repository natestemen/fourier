import Fourier.SecondaryRuns

/-!
# One band exchange as a grid of mixed ribbon exchanges

Use the horizontal-first order or its adjoint. The trace checks
every intermediate placement. Its physical permutation is the
original stable band exchange and it takes at most v ribbon slots.
-/

noncomputable section
namespace Fourier.Secondary.Crossing
open Benes Young Young.Cut Young.Cut.Panel Contents Strip

variable {N v j : ℕ} {P : Plan N} (A : Shapes P v j) (c : Crossing)

def ribbons (v : ℕ) :=
  if c.vertical c.move.x then
    (cross (c.runs v true) (c.runs v false)).reverse.map Move.flip
  else cross (c.runs v false) (c.runs v true)

theorem ribbons_trace (v : ℕ) :
    Trace (c.runs v false ++ c.runs v true) (c.ribbons v)
      (c.runs v true ++ c.runs v false) := by
  unfold ribbons
  split
  · exact (cross_trace _ _).back
  · exact cross_trace _ _

theorem ribbons_pair {m : Move} (hm : m ∈ c.ribbons v) :
    m.x ∈ c.runs v false ∧ m.y ∈ c.runs v true := by
  unfold ribbons at hm
  split at hm
  · obtain ⟨m,hm',rfl⟩ := List.mem_map.mp hm
    exact (cross_mem (List.mem_reverse.mp hm')).symm
  · exact cross_mem hm

theorem ribbon_signs (h : c.Mixed) {m : Move} (hm : m ∈ c.ribbons v) :
    c.sign m.x.side ≠ c.sign m.y.side := by
  obtain ⟨hx,hy⟩ := c.ribbons_pair hm
  rw [(row_slots hx).1,(row_slots hy).1]
  exact c.opposite h

theorem ribbon_count (v : ℕ) : (c.ribbons v).length = c.count v false * c.count v true := by
  unfold ribbons
  split <;> simp [cross_count,runs,Nat.mul_comm]

theorem distinct (v : ℕ) : (c.runs v true ++ c.runs v false).Nodup := by
  refine List.nodup_append.mpr ⟨row_nodup _ _ List.nodup_range,row_nodup _ _ List.nodup_range,?_⟩
  intro x hx y hy e
  subst y
  have contra := (row_slots hx).1.symm.trans (row_slots hy).1
  contradiction

def execute (a : ℕ) :=
  run N (c.length A) (a + width (volume A) c.move.pre) (c.ribbons v)

variable {a : ℕ}

theorem fit (ok : a + width (volume A) c.move.pre +
      (volume A c.move.x + volume A c.move.y) ≤ N) :
    a + width (volume A) c.move.pre +
      (width (c.length A) (c.runs v false) + width (c.length A) (c.runs v true)) ≤ N := by
  rw [c.run_width,c.run_width]
  exact ok

theorem execute_perm (ok : a + width (volume A) c.move.pre +
      (volume A c.move.x + volume A c.move.y) ≤ N) :
    (c.execute A a).perm = (c.move.run N (volume A) a).perm := by
  rw [execute,(c.ribbons_trace v).exchange (c.distinct v) (c.fit A ok),
    Move.run,dif_pos ok,Program.perm,Gate.perm,if_neg (by decide)]
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [panel_at,panel_at,c.run_width,c.run_width]
  rfl

theorem execute_slots (ok : a + width (volume A) c.move.pre +
      (volume A c.move.x + volume A c.move.y) ≤ N) :
    (c.execute A a).primitives = (c.ribbons v).length := by
  exact ((c.ribbons_trace v).valid (w := c.length A) (N := N)
    (a := a + width (volume A) c.move.pre) (by rw [width_append];exact c.fit A ok)).2.2.2.2

end Fourier.Secondary.Crossing
