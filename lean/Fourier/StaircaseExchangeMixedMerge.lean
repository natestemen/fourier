import Fourier.StaircaseExchangeMixedEdges

/-!
# Linear mixed-cell bound per pair of participating chunks

The strict charge is at most 23w per pair in the primary sweep. This
includes the central triangle, the high extreme against that triangle,
and the low extreme against everything higher. Only middle keys appear
on the charged diagonal. An ordinary sweep needs at most 2w per pair
in either calculation.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j z s : ℕ} {P : Plan N} (A : Shapes P v j)

theorem first_boundary {high height m n : ℕ} (high_ok : high*z ≤ 3*m*v)
    (height_ok : height ≤ n*(2*z)) : high*height ≤ 6*m*n*v := by
  calc
    _ ≤ high*(n*(2*z)) := Nat.mul_le_mul_left _ height_ok
    _ = (high*z)*(2*n) := by ring
    _ ≤ 3*m*v*(2*n) := Nat.mul_le_mul_right _ high_ok
    _ = _ := by ring

theorem last_boundary {high low width m n : ℕ} (pos : 0 < z) (room : v ≤ z^2)
    (high_ok : high*z ≤ 3*m*v) (width_ok : width ≤ m*(2*z)) (low_ok : low*z ≤ 3*n*v) :
    (width+high)*low ≤ 15*m*n*v := by
  have capped : high ≤ 3*m*z := by
    apply Nat.le_of_mul_le_mul_right _ pos
    exact high_ok.trans ((Nat.mul_le_mul_left _ room).trans_eq (by ring))
  calc
    _ ≤ (m*(2*z)+3*m*z)*low := Nat.mul_le_mul_right _ (Nat.add_le_add width_ok capped)
    _ = 5*m*(low*z) := by ring
    _ ≤ 5*m*(3*n*v) := Nat.mul_le_mul_left _ low_ok
    _ = _ := by ring

theorem primary_triangle (a d : Bool) (cs es : List ℕ) (pos : 0 < z) (room : v ≤ z^2) (s : ℕ) :
    triangle (amount A z (groups a cs) true) (amount A z (groups d es) false)
      (primary v z s) ≤ 23*cs.length*es.length*v := by
  let f := amount A z (groups a cs) true
  let g := amount A z (groups d es) false
  let ms := (interior v z s).map middle
  have center := (middle_cost A a d cs es (middle_sub v z s) middle_whole).1
  have tail := first_boundary (high_runs A a cs pos s) (middle_height A d es z s)
  have head := last_boundary pos room (high_runs A a cs pos s)
    (middle_width A a cs z s) (low_runs A d es pos s)
  change triangle f g (low v z s :: (ms ++ [high v z s])) ≤ _
  rw [triangle,total_append,triangle_snoc,show total f [high v z s] = f (high v z s) by simp [total]]
  apply (Nat.add_le_add head (Nat.add_le_add center tail)).trans
  exact le_of_eq (by ring)

theorem primary_diagonal (a d : Bool) (cs es : List ℕ) (z s : ℕ) :
    diagonal (amount A z (groups a cs) true) (amount A z (groups d es) false)
      (primary v z s) ≤ 2*cs.length*es.length*v := by
  rw [primary,diagonal_snoc _ _ _ _ rfl,diagonal,if_pos (by rfl),zero_add]
  exact (middle_cost A a d cs es (middle_sub v z s) middle_whole).2

def Charge (z : ℕ) (bs : List Bin) (k : ℕ) :=
  ∀ (a d : Bool) (cs es : List ℕ),
    cost A z (merge (groups a cs) (groups d es) bs) ≤ k*cs.length*es.length*v ∧
      cost A z (ties (groups a cs) (groups d es) bs) ≤ 2*cs.length*es.length*v

theorem primary_charge (pos : 0 < z) (room : v ≤ z^2) (s : ℕ) :
    Charge A z (primary v z s) 23 := by
  intro a d cs es
  rw [merge_cost,ties_cost _ _ _ _ _ (primary_ties _ _ _)]
  refine ⟨primary_triangle A _ _ _ _ pos room _,?_⟩
  exact (primary_diagonal A _ _ _ _ _ _).trans_eq (by ring)

theorem ordinary_charge (s : ℕ) : Charge A 0 (secondary s) 2 := by
  intro a d cs es
  rw [secondary,merge_cost,ties_cost _ _ _ _ _ (middle_ties _)]
  have h : ∀ i ∈ List.range s, Whole v 0 i := fun _ _ => .inl rfl
  exact ⟨(middle_cost A _ _ _ _ (.refl _) h).1,
    (middle_cost A _ _ _ _ (.refl _) h).2.trans_eq (by ring)⟩

end Fourier.Staircase.Exchange.Mixed
