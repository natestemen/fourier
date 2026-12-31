import Fourier.StaircaseExchangeEmpty

/-!
# Width and real-run counts of the two exceptional ties

Only the horizontal lines of the low extreme and the vertical lines
of the high extreme enter a virtual cut. Their numbers form geometric
sums on each chunk. Splitting actual lines at z costs at most one
rounding term per such line. Both sides of either tie therefore fit
the same public bank of 5b/z slots.
-/

namespace Fourier.Staircase.Exchange
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {v j z s b N : ℕ} {P : Plan N} {A : Shapes P v j}

theorem geometrically_spaced {xs : List ℕ} {u : ℕ}
    (dec : xs.Pairwise (fun a b => b*2 ≤ a)) (bound : ∀ i ∈ xs, i ≤ u) :
    xs.sum ≤ 2*u := by
  induction xs generalizing u with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨sep,dec⟩ := List.pairwise_cons.mp dec
    have upper := bound x List.mem_cons_self
    have rest := ih (u := x/2) dec (fun i hi => (Nat.le_div_iff_mul_le (by decide)).mpr (sep i hi))
    rw [List.sum_cons]
    omega

theorem H_spacing (i k : ℕ) (h : i < k) : Reading.H i * 2 ≤ Reading.H k := by
  rw [Reading.H,Reading.width,Reading.H,Reading.width,← pow_succ]
  exact Nat.pow_le_pow_right (by decide) h

theorem V_spacing (v i k : ℕ) (h : i < k) : Reading.V v k * 2 ≤ Reading.V v i := by
  rw [← Nat.le_div_iff_mul_le (by decide : 0 < 2),Reading.V,Reading.V,
    Nat.div_div_eq_div_mul]
  exact Nat.div_le_div_left (H_spacing i k h) (by unfold Reading.width; positivity)

theorem low_sum (v s : ℕ) (pos : 0 < z) :
    ((below v z s).map Reading.H).sum ≤ 2*(v/z) := by
  rw [← List.sum_reverse]
  apply geometrically_spaced
  · rw [List.pairwise_reverse]
    exact (List.pairwise_lt_range.filter _).map Reading.H H_spacing
  · intro x hx
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp (List.mem_reverse.mp hx)
    have m : z ≤ Reading.V v i := of_decide_eq_true (List.mem_filter.mp hi).2
    rw [Nat.le_div_iff_mul_le pos,Nat.mul_comm]
    exact (Nat.le_div_iff_mul_le (by unfold Reading.H Reading.width; positivity)).mp m

theorem high_sum (v s : ℕ) (pos : 0 < z) :
    ((above v z s).map (Reading.V v)).sum ≤ 2*(v/z) := by
  apply geometrically_spaced
  · exact ((List.pairwise_lt_range.filter _).filter _).map _ (V_spacing v)
  · intro x hx
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hx
    exact Nat.div_le_div_left (of_decide_eq_true (List.mem_filter.mp hi).2 : z ≤ Reading.H i) pos

def lines (v : ℕ) (d : Bool) (xs : List Slot) := (xs.map fun x => cap v x d).sum

theorem rows_lines (side d : Bool) (cs ks : List ℕ) (v : ℕ) :
    lines v d (rows side cs ks) =
      cs.length * (ks.map (if d then Reading.V v else Reading.H)).sum := by
  induction cs with
  | nil => simp [lines,rows]
  | cons c cs ih =>
    rw [rows,List.flatMap_cons,← rows,lines,List.map_append,List.sum_append]
    rw [show (List.map (fun x => cap v x d) (rows side cs ks)).sum =
      cs.length*(ks.map (if d then Reading.V v else Reading.H)).sum from ih]
    cases d <;> simp [row,cap,Nat.succ_mul,Nat.add_comm,Function.comp_def]

theorem exceptional_lines {t : Job} (pos : 0 < z)
    (ht : t ∈ sweep (primary v z s) j) (same : t.virtual) :
    lines v t.left t.xs ≤ j*(2*(v/z)) ∧ lines v t.right t.ys ≤ j*(2*(v/z)) := by
  have mem : exception t ∈ (exceptions (sweep (primary v z s) j)).map exception :=
    List.mem_map.mpr ⟨t,List.mem_filter.mpr ⟨ht,same⟩,rfl⟩
  rw [two_primary,List.mem_cons,List.mem_singleton] at mem
  rcases mem with h|h <;>
    simp only [exception,Prod.mk.injEq] at h <;>
    rw [h.1,h.2.1,h.2.2.1,h.2.2.2,rows_lines,rows_lines,List.length_range]
  · exact ⟨Nat.mul_le_mul_left _ (low_sum _ _ pos),Nat.mul_le_mul_left _ (low_sum _ _ pos)⟩
  · exact ⟨Nat.mul_le_mul_left _ (high_sum _ _ pos),Nat.mul_le_mul_left _ (high_sum _ _ pos)⟩

end Fourier.Staircase.Exchange
