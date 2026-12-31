import Fourier.StaircaseExchangeMixedBands

/-!
# The triangular charge of an entire merge

The prefix of horizontal groups at any strict inversion has at most
one dyadic height per chunk in total, measured at the current key.
Summing the resulting weight on actual column counts uses the band
area inequality. This argument also handles the diagonal directly.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j z s : ℕ} {P : Plan N} (A : Shapes P v j)

def weight (f : Bin → ℕ) (ks : List ℕ) :=
  (ks.map fun i => Reading.H i * f (middle i)).sum

theorem weight_cons (f : Bin → ℕ) (k : ℕ) (ks : List ℕ) :
    weight f (k::ks) = Reading.H k * f (middle k) + weight f ks := by simp [weight]

theorem value_range (f : ℕ → ℕ) (s : ℕ) :
    ((List.range s).map f).sum = ∑ i ∈ Finset.range s, f i := by
  induction s with
  | zero => simp
  | succ s ih => rw [List.range_succ,List.map_append,List.sum_append,List.map_singleton,
      List.sum_singleton,ih,Finset.sum_range_succ]

theorem weighted_cols (d : Bool) (a : ℕ) {ks : List ℕ} (sub : ks.Sublist (List.range s)) :
    (ks.map (fun i => Reading.H i * cols A d a i)).sum ≤ 2*v := by
  apply ((sub.map _).sum_le_sum (fun _ _ => Nat.zero_le _)).trans
  rw [value_range]
  by_cases ha : a < j
  · simp only [cols,dif_pos ha]
    exact (Bands.col_sum (A d ⟨a,ha⟩) s).trans (Nat.mul_le_mul_left _ (Nat.min_le_left _ _))
  · simp [cols,ha]

theorem weight_bound (d : Bool) (as : List ℕ) {ks : List ℕ}
    (sub : ks.Sublist (List.range s)) (ok : ∀ i ∈ ks, Whole v z i) :
    weight (amount A z (groups d as) true) ks ≤ as.length * (2*v) := by
  induction as with
  | nil => simp [weight,amount,groups,rows,runs,word]
  | cons a as ih =>
    rw [weight]
    simp only [amount_middle,mul_add,List.sum_map_add,List.length_cons,Nat.succ_mul as.length,
      Nat.add_comm (as.length * _)]
    exact Nat.add_le_add ((List.sum_le_sum fun i hi => Nat.mul_le_mul_left (Reading.H i)
      (vertical_limit A d a (ok i hi))).trans (weighted_cols A d a sub)) ih

variable {f g : Bin → ℕ} {m : ℕ} {ks : List ℕ}

theorem triangle_charge (f : Bin → ℕ) (ord : ks.Pairwise (· < ·))
    (small : ∀ i ∈ ks, g (middle i) ≤ m * Reading.H i)
    {p : ℕ} (bound : ∀ i ∈ ks, p ≤ m * Reading.H i) :
    triangle f g (ks.map middle) + total f (ks.map middle)*p ≤ m * weight f ks := by
  induction ks generalizing p with
  | nil => simp [triangle,total,weight]
  | cons k ks ih =>
    obtain ⟨prior,ord⟩ := List.pairwise_cons.mp ord
    have now := small k List.mem_cons_self
    have prev := bound k List.mem_cons_self
    have step (i : ℕ) (hi : i ∈ ks) : p + g (middle k) ≤ m * Reading.H i :=
      (Nat.add_le_add prev now).trans (by
        rw [← Nat.mul_add,← Nat.mul_two]
        exact Nat.mul_le_mul_left _ (H_spacing k i (prior i hi)))
    have next := ih ord (fun _ hi => small _ (List.mem_cons_of_mem _ hi)) step
    rw [List.map_cons,triangle,total_cons,weight_cons]
    calc
      _ = (triangle f g (ks.map middle) + total f (ks.map middle)*(p + g (middle k))) +
          p*f (middle k) := by ring
      _ ≤ m * weight f ks + (m*Reading.H k)*f (middle k) :=
        Nat.add_le_add next (Nat.mul_le_mul_right _ prev)
      _ = _ := by ring

theorem diagonal_charge (f : Bin → ℕ)
    (small : ∀ i ∈ ks, g (middle i) ≤ m * Reading.H i) :
    diagonal f g (ks.map middle) ≤ m * weight f ks := by
  induction ks with
  | nil => simp [diagonal,weight]
  | cons k ks ih =>
    rw [List.map_cons,diagonal,weight_cons,Nat.mul_add]
    have next := ih (fun i hi => small i (List.mem_cons_of_mem _ hi))
    apply Nat.add_le_add _ next
    change f (middle k)*g (middle k) ≤ _
    rw [Nat.mul_comm,← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (small _ List.mem_cons_self)

/-- Either orientation of the two sides is allowed. The factor is
proportional to the actual number of participating block pairs. -/
theorem middle_cost (a d : Bool) (cs es : List ℕ) (sub : ks.Sublist (List.range s))
    (ok : ∀ i ∈ ks, Whole v z i) :
    let f := amount A z (groups a cs) true
    let g := amount A z (groups d es) false
    triangle f g (ks.map middle) ≤ 2*cs.length*es.length*v ∧
      diagonal f g (ks.map middle) ≤ 2*cs.length*es.length*v := by
  intro f g
  have ord := List.pairwise_lt_range.sublist sub
  have small : ∀ i ∈ ks, g (middle i) ≤ es.length * Reading.H i :=
    fun i hi => height_limit A d es (ok i hi)
  have w : es.length * weight f ks ≤ 2*cs.length*es.length*v := by
    apply (Nat.mul_le_mul_left _ (weight_bound A a cs sub ok)).trans
    exact le_of_eq (by ring)
  have ht := triangle_charge f ord small (p := 0) (fun _ _ => Nat.zero_le _)
  simp only [Nat.mul_zero,Nat.add_zero] at ht
  exact ⟨ht.trans w,(diagonal_charge f small).trans w⟩

end Fourier.Staircase.Exchange.Mixed
