import Fourier.PrimaryWords

/-!
# Public line and piece budgets

Each dyadic group of consecutive line indices consumes at most
one chunk's worth of harmonic padding. Splitting a line into small
pieces preserves its padded length and adds at most one rounding
slot. The two orientation regimes yield distinct public word bounds.
-/

noncomputable section
namespace Fourier.Primary
open Young.Cut.Panel Secondary Contents Layout Strip Finset

def harmonic (v n : ℕ) := ∑ k ∈ range n, v / (k+1)

theorem dyadic (v s : ℕ) : harmonic v (2^s - 1) ≤ s*v := by
  induction s with
  | zero => simp [harmonic]
  | succ s ih =>
    have pos : 0 < 2^s := by positivity
    have cut : 2^(s+1) - 1 = (2^s-1) + 2^s := by rw [pow_succ];omega
    unfold harmonic at ih ⊢
    rw [cut,sum_range_add,Nat.succ_mul]
    refine Nat.add_le_add ih ?_
    calc
      _ ≤ ∑ _k ∈ range (2^s), v / (2^s) := by
        exact sum_le_sum fun k _ => Nat.div_le_div_left (by omega) pos
      _ = 2^s * (v / (2^s)) := by simp
      _ ≤ v := Nat.mul_div_le _ _

theorem harmonic_bound {v n s : ℕ} (lt : n < 2^s) : harmonic v n ≤ s*v := by
  apply le_trans _ (dyadic v s)
  exact sum_le_sum_of_subset (range_mono (by omega))

def slotsPerSlab (v z n : ℕ) := ∑ k ∈ range n, pieceCount z (v / (k+1))

theorem piece_budget {s n z v : ℕ} (pos : 0 < z) (lt : n < 2^s) :
    slotsPerSlab v z n * z ≤ s*v + n*z := by
  rw [slotsPerSlab,sum_mul]
  calc
    _ ≤ ∑ k ∈ range n, (v / (k+1) + z) :=
      sum_le_sum fun k _ => (piece_bounds pos _).2
    _ = harmonic v n + n*z := by simp [harmonic,sum_add_distrib]
    _ ≤ _ := Nat.add_le_add (harmonic_bound lt) le_rfl

variable {N b z : ℕ} {P : Plan N} (A : Saved P b) (i : Key b) (l : Fin (t b)) (d : Orientation)

def wordSlots (b z l : ℕ) (d : Orientation) :=
  Reading.count b * slotsPerSlab (w b) z (cap (w b) l d)

theorem slab_length (r : Fin (Reading.count b)) (z : ℕ) :
    (slabWord A i l d z r).length = slotsPerSlab (w b) z (cap (w b) l d) := by
  unfold slabWord slotsPerSlab
  generalize cap (w b) l d = n
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.flatMap_append,List.length_append,ih,sum_range_succ]
    simp [pieceLine]

theorem word_length (z : ℕ) : (word A i l d z).length = wordSlots b z l d := by
  rw [word,List.length_flatMap]
  simp only [slab_length,List.map_const',List.length_finRange,List.sum_replicate,
    smul_eq_mul,wordSlots]

theorem cap_small (sch : Schedule b) (l : Fin (t b)) (d : Orientation) :
    cap (w b) l d < 2^t b := by
  cases d
  · exact lt_of_le_of_lt (Nat.div_le_self _ _) (stop sch)
  · exact Nat.pow_lt_pow_right (by decide : 1 < 2) l.isLt

theorem word_budget (sch : Schedule b) (l : Fin (t b)) (d : Orientation) (pos : 0 < z) :
    wordSlots b z l d * z ≤ Reading.count b * (t b*w b + cap (w b) l d*z) := by
  rw [wordSlots,Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ (piece_budget pos (cap_small sch l d))

theorem same_budget (sch : Schedule b) (l : Fin (t b)) (d : Orientation) (pos : 0 < z)
    (tiny : cap (w b) l d*z ≤ w b) :
    wordSlots b z l d * z ≤ Reading.count b * ((t b+1)*w b) := by
  apply (word_budget sch l d pos).trans
  rw [Nat.succ_mul]
  exact Nat.mul_le_mul_left _ (Nat.add_le_add le_rfl tiny)

theorem mixed_budget (sch : Schedule b) (l : Fin (t b)) (d : Orientation) (pos : 0 < z)
    (cut : b ≤ z^2) (small : cap (w b) l d ≤ z) :
    wordSlots b z l d ≤ Reading.count b * (t b+1)*z := by
  apply Nat.le_of_mul_le_mul_right _ pos
  apply (word_budget sch l d pos).trans
  have hw : w b ≤ z*z := (Nat.div_le_self b M).trans (by rwa [← pow_two])
  calc
    _ ≤ Reading.count b * (t b*(z*z)+z*z) := Nat.mul_le_mul_left _
      (Nat.add_le_add (Nat.mul_le_mul_left _ hw) (Nat.mul_le_mul_right _ small))
    _ = _ := by ring

end Fourier.Primary
