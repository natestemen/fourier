import Fourier.StaircasePortLoss
import Fourier.GridCoordinates

/-!
# A short common partition of the two row-length functions

Records may be in any order. Nonempty half-open intervals partition
[0, R.card + S.card). The sole permitted empty record is the all-zero
sentinel, and an arbitrary number of sentinels is allowed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cauchy.Cuts
open DiagramWindow Finset Port.Tail

structure Tile where
  lo : ℕ
  hi : ℕ
  r : ℕ
  s : ℕ

def empty : Tile := ⟨0,0,0,0⟩
def In (t : Tile) (j : ℕ) : Prop := t.lo ≤ j ∧ j < t.hi

structure Covers {m : ℕ} (R S : YoungDiagram) (T : Fin m → Tile) : Prop where
  legal : ∀ i, T i = empty ∨ (T i).lo < (T i).hi ∧ (T i).hi ≤ R.card + S.card
  rows : ∀ i j, In (T i) j → R.rowLen j = (T i).r ∧ S.rowLen j = (T i).s
  cover : ∀ j < R.card + S.card, ∃! i, In (T i) j

variable {R S : YoungDiagram} {m : ℕ} {T : Fin m → Tile} (h : Covers R S T)

include h in
theorem Covers.bounded (i : Fin m) :
    (T i).lo ≤ (T i).hi ∧ (T i).hi ≤ R.card + S.card ∧
      (T i).r ≤ R.card ∧ (T i).s ≤ S.card := by
  rcases h.legal i with e|⟨lt,le⟩
  · simp [e,empty]
  obtain ⟨a,b⟩ := h.rows i _ ⟨le_rfl,lt⟩
  exact ⟨lt.le,le,a ▸ row_bound R _,b ▸ row_bound S _⟩

include h in
theorem Covers.sum (f : ℕ → ℕ) :
    (∑ j ∈ range (R.card + S.card), f j) =
      ∑ i, ∑ j ∈ Ico (T i).lo (T i).hi, f j := by
  have iv (i : Fin m) : Ico (T i).lo (T i).hi =
      (range (R.card+S.card)).filter (In (T i)) := by
    ext j
    simp only [mem_Ico,mem_filter,mem_range,In]
    have := (h.bounded i).2.1
    omega
  simp only [iv,sum_filter]
  rw [sum_comm]
  apply sum_congr rfl
  intro j hj
  obtain ⟨i,hi,eq⟩ := h.cover j (mem_range.mp hj)
  rw [sum_eq_single i]
  · rw [if_pos hi]
  · exact fun t _ ne => if_neg (fun ht => ne (eq t ht))
  · simp

def changeAt (v : Bool) (r s : ℕ) := if v then s-r else r-s

def Tile.mass (t : Tile) (v : Bool) := (t.hi-t.lo) * changeAt v t.r t.s

def Tile.coord (t : Tile) (o : ℕ) := t.s+o-t.lo

def charges (T : Fin m → Tile) (v : Bool) (o q : ℕ) :=
  ∑ i, if (T i).coord o ≤ q then (T i).mass v else 0

/-- The free key lies on an interval boundary. Its grid coordinate
cuts the run-start coordinates at exactly that row. -/
structure Break (R S : YoungDiagram) (o k q : ℕ) : Prop where
  split : ∀ j, k = j+1 → R.rowLen j ≠ R.rowLen k ∨ S.rowLen j ≠ S.rowLen k
  coord : ∀ j < R.card + S.card, S.rowLen j + o - j ≤ q ↔ k ≤ j

variable {o q k : ℕ}

include h in
theorem by_tiles (v : Bool) (b : Break R S o k q) :
    charges T v o q = suffix (R.card+S.card)
      (fun j => changeAt v (R.rowLen j) (S.rowLen j)) k := by
  rw [suffix,h.sum]
  apply sum_congr rfl
  intro i _
  have uniform (j : ℕ) (hj : j ∈ Ico (T i).lo (T i).hi) :
      (if k ≤ j then changeAt v (R.rowLen j) (S.rowLen j) else 0) =
        if (T i).coord o ≤ q then changeAt v (T i).r (T i).s else 0 := by
    obtain ⟨lo,hi⟩ := mem_Ico.mp hj
    obtain ⟨r,s⟩ := h.rows i _ ⟨lo,hi⟩
    have atLo := h.rows i _ ⟨le_rfl,lo.trans_lt hi⟩
    have test : (T i).coord o ≤ q ↔ k ≤ (T i).lo := by
      rw [Tile.coord,← atLo.2]
      exact b.coord _ ((lo.trans_lt hi).trans_le (h.bounded i).2.1)
    have e : k ≤ j ↔ k ≤ (T i).lo := by
      refine ⟨fun le => ?_,fun p => p.trans lo⟩
      by_contra! gt
      have prev := h.rows i (k-1) ⟨by omega,by omega⟩
      have now := h.rows i k ⟨by omega,by omega⟩
      exact (b.split (k-1) (by omega)).elim (fun ne => ne (prev.1.trans now.1.symm))
        (fun ne => ne (prev.2.trans now.2.symm))
    simp only [r,s,e,test]
  rw [sum_congr rfl uniform,sum_const,Nat.card_Ico,smul_eq_mul,Tile.mass]
  split <;> simp

end Fourier.Staircase.Cauchy.Cuts
