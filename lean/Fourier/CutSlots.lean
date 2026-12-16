import Fourier.CutWidth
import Mathlib.Data.Finset.SymmDiff

/-!
# Sparse coordinates of every live singleton cut

Use one optional pair per row for the matching and one per path
edge for the symmetric difference. Replaying the latter from the
empty diagram recovers every vertex, regardless of edge direction.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Edge Strip Finset YoungDiagram

def pairSlot (u : Finset Cell) : Cell := ∑ p ∈ u, (p.1+1,p.2+1)

theorem slot_cases {u : Finset Cell} (hu : u.card ≤ 1) :
    u = ∅ ∨ ∃ p, u = {p} := by
  rcases Nat.eq_zero_or_pos u.card with h|h
  · exact .inl (card_eq_zero.mp h)
  · exact .inr (card_eq_one.mp (by omega))

theorem pairSlot_inj {u v : Finset Cell} (hu : u.card ≤ 1) (hv : v.card ≤ 1)
    (h : pairSlot u = pairSlot v) : u = v := by
  rcases slot_cases hu with rfl | ⟨⟨i,j⟩,rfl⟩ <;>
    rcases slot_cases hv with rfl | ⟨⟨a,b⟩,rfl⟩ <;>
    simp [pairSlot,Prod.ext_iff] at h ⊢
  exact h

theorem pairSlot_range {n : ℕ} {u : Finset Cell} (hu : u.card ≤ 1)
    (range : ∀ p ∈ u, p.1 < n ∧ p.2 < n) :
    (pairSlot u).1 ≤ n ∧ (pairSlot u).2 ≤ n := by
  rcases slot_cases hu with rfl|⟨p,rfl⟩
  · simp [pairSlot]
  · simpa [pairSlot] using range p (mem_singleton_self _)

namespace Position
variable {n : ℕ} {s : Orientation} (P : Position n)
    (x : (grid s).Cut P.path P.pending)

def partners (i : ℕ) : Finset Cell :=
  P.pending.toFinset.filter fun p => ∃ h : p ∈ P.pending, p.1 = i ∧ x.bits ⟨p,h⟩ = true

theorem partner_iff (p : {c // c ∈ P.pending}) :
    p.val ∈ P.partners x p.val.1 ↔ x.bits p = true := by
  simp [partners,p.property]

theorem count_partners (i : ℕ) :
    (P.partners x i).card = RectangleSchedule.pending Prod.fst i x.bits := by
  rw [partners,card_eq_sum_ones,sum_filter]
  refine sum_congr rfl fun p hp => ?_
  have yes := List.mem_toFinset.mp hp
  simp [yes]

theorem one_partner {i : ℕ} (hi : i < n) : (P.partners x i).card ≤ 1 := by
  obtain ⟨j,e⟩ := List.mem_iff_getElem?.mp (P.row_mem hi)
  rw [count_partners]
  exact Link.fits (x.link j _ e)

def delta (j : ℕ) := (x.shape j).cells ∆ (x.shape (j+1)).cells

theorem one_delta (j : ℕ) (hj : j < P.path.length) : (P.delta x j).card ≤ 1 := by
  have link := x.link j P.path[j] (List.getElem?_eq_getElem hj)
  have inc := P.increments x j hj
  unfold delta
  generalize P.path[j] = e at link
  cases e with
  | row i =>
    have sub := cells_subset_iff.mpr link.1.le
    rw [symmDiff_comm,symmDiff_of_le sub,card_sdiff_of_subset sub]
    change (x.shape j).card - (x.shape (j+1)).card ≤ 1
    omega
  | col i =>
    have sub := cells_subset_iff.mpr link.1.le
    rw [symmDiff_of_le sub,card_sdiff_of_subset sub]
    change (x.shape (j+1)).card - (x.shape j).card ≤ 1
    omega

theorem recover {y : (grid s).Cut P.path P.pending}
    (a : ∀ i < n, P.partners x i = P.partners y i)
    (b : ∀ j < P.path.length, P.delta x j = P.delta y j) : x = y := by
  apply Cut.ext
  · funext p
    apply Bool.eq_iff_iff.mpr
    rw [← P.partner_iff x,← P.partner_iff y,a _ (P.pending_bound p.property).1]
  · funext j
    induction j with
    | zero => rw [x.start,y.start]
    | succ j ih =>
      by_cases hj : j < P.path.length
      · have e := b j hj
        unfold delta at e
        rw [ih,symmDiff_right_inj] at e
        exact YoungDiagram.ext e
      · rw [x.finish _ (by omega),y.finish _ (by omega)]

end Position
end Fourier.RectangleSchedule.UnitGrid.Chunks
