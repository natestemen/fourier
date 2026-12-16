import Fourier.EmptyColumn

/-!
# Exhaustion of the physical outputs of a geometric column

For an empty incoming corner, each allowed geometric sector carries
exactly the squared modulus of its compressed coefficient. Different
sectors are disjoint and the masses sum to one. Thus no amplitude can
escape the sectors, even on an arbitrary pair of terminal tableaux.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge

variable {g : Geometry} {r q j : ℕ}
  (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j)

def Seen (l : x.terminal) : Prop := Unchanged r (column r j) x y ∧ x.Reads y l.2.1

variable {x y} (signs : g.Opposite r q) (hj : j < q) (Q : Tableau (x.oldShape r))
  (empty : g.right = ⊥)

theorem Seen.unique {z : g.ColumnEnd r q j} {l : x.terminal}
    (a : x.Seen y l) (b : x.Seen z l) : y = z :=
  Reads.unique a.1 b.1 a.2 b.2

private theorem right_norm (eq : Unchanged r (column r j) x y) :
    (∑ Z : Tableau (shapeAt eq le_rfl),
      conj (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ)) = 1 := by
  apply Cut.rightAt_mass
  change Valid _ (x.old r) (y.emitted r)
  rw [eq.last]
  exact y.completedLink.1

include empty in
theorem sector_mass (y : g.ColumnEnd r q j) :
    (∑ l : x.terminal, if x.Seen y l then
      conj (x.output signs hj Q l) * x.output signs hj Q l else 0) =
      conj (columnMap signs hj (Pi.single x 1) y) * columnMap signs hj (Pi.single x 1) y := by
  by_cases eq : Unchanged r (column r j) x y
  · rw [Fintype.sum_sigma, Fintype.sum_eq_single (shapeAt eq le_rfl)]
    · rw [Fintype.sum_prod_type]
      let c := columnMap signs hj (Pi.single x 1) y
      let A := (x.path signs hj r le_rfl).emitted (B := shapeAt eq le_rfl)
      let D := Cut.rightAt (B := shapeAt eq le_rfl) (x.length_eq signs hj) (g.sign (col j)) Q
      have hx (Y : Tableau (shapeAt eq le_rfl)) :
          (∑ Z : Tableau (shapeAt eq le_rfl), if x.Seen y ⟨_,Y,Z⟩ then
            conj (x.output signs hj Q ⟨_,Y,Z⟩) * x.output signs hj Q ⟨_,Y,Z⟩ else 0) =
          (if x.Reads y Y then conj (A Y) * A Y else 0) * (conj c * c) := by
        by_cases hy : x.Reads y Y
        · rw [if_pos hy]
          have hz : (∑ Z, conj (D Z : ℂ) * (D Z : ℂ)) = 1 := right_norm signs hj Q eq
          conv_rhs => rw [← one_mul (conj (A Y) * A Y), ← hz, Finset.sum_mul, Finset.sum_mul]
          refine Finset.sum_congr rfl fun Z _ => ?_
          rw [if_pos (show x.Seen y ⟨_,Y,Z⟩ from ⟨eq,hy⟩),
            output_at signs hj Q eq empty Y Z hy]
          simp only [map_mul,D,A,c]
          ring
        · simp [Seen,hy]
      simp_rw [hx]
      rw [← Finset.sum_mul, show (∑ Y, if x.Reads y Y then conj (A Y) * A Y else 0) = 1
        from emitted_mass signs hj eq empty, one_mul]
    · intro B ne
      apply Finset.sum_eq_zero
      intro u _
      exact if_neg fun h => ne (Subtype.ext (show B.val = y.emitted r from h.2.tip))
  · have z : columnMap signs hj (Pi.single x 1) y = 0 :=
      Classical.byContradiction fun nz => eq (column_support signs hj nz)
    simp [Seen,eq,z]

private theorem exhaustion {ι κ : Type} [Fintype ι] [Fintype κ] (F : ι → ℂ)
    (P : κ → ι → Prop) (uniq : ∀ {i a b}, P a i → P b i → a = b)
    (total : (∑ i, conj (F i) * F i) = 1)
    (sectors : (∑ a, ∑ i, if P a i then conj (F i) * F i else 0) = 1)
    (i : ι) (nz : F i ≠ 0) : ∃ a, P a i := by
  let loss (j : ι) := if ∃ a, P a j then 0 else Complex.normSq (F j)
  have split (j : ι) : conj (F j) * F j -
      (∑ a, if P a j then conj (F j) * F j else 0) = (loss j : ℂ) := by
    by_cases h : ∃ a, P a j
    · obtain ⟨a,ha⟩ := h
      rw [Fintype.sum_eq_single a, if_pos ha, sub_self]
      · simp [loss,show ∃ a, P a j from ⟨a,ha⟩]
      · exact fun b hb => if_neg (fun h => hb (uniq h ha))
    · have hn : ∀ a, ¬ P a j := not_exists.mp h
      simp only [loss, if_neg h]
      simp only [hn, if_false, Finset.sum_const_zero, sub_zero]
      rw [mul_comm, Complex.mul_conj]
  have zero : ∑ j, loss j = 0 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_sum,Complex.ofReal_zero]
    simp_rw [← split]
    rw [Finset.sum_sub_distrib,total,Finset.sum_comm,sectors,sub_self]
  have nn (j) : 0 ≤ loss j := by
    unfold loss
    split
    · rfl
    · exact Complex.normSq_nonneg _
  have le := Finset.single_le_sum (f := loss) (fun j _ => nn j) (Finset.mem_univ i)
  rw [zero] at le
  by_contra hn
  rw [show loss i = Complex.normSq (F i) from if_neg hn] at le
  exact nz (Complex.normSq_eq_zero.mp (le_antisymm le (Complex.normSq_nonneg _)))

include empty in
theorem output_support (l : x.terminal) (nz : x.output signs hj Q l ≠ 0) : ∃ y, x.Seen y l := by
  refine exhaustion (x.output signs hj Q) x.Seen (fun a b => a.unique b)
    (x.output_norm signs hj Q) ?_ l nz
  simp_rw [sector_mass signs hj Q empty]
  exact columnMap_norm signs hj x

include empty in
theorem expansion {B : Shape (x.count r)} (Y Z : Tableau B) :
    x.output signs hj Q ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ∑ y : g.ColumnEnd r q j,
          (if x.Reads y Y then (x.path signs hj r le_rfl).emitted Y else 0) *
            columnMap signs hj (Pi.single x 1) y := by
  by_cases h : ∃ y, x.Seen y ⟨B,Y,Z⟩
  · obtain ⟨y,hy⟩ := h
    rw [Fintype.sum_eq_single y, if_pos hy.2, output_at signs hj Q hy.1 empty Y Z hy.2]
    intro t ne
    by_cases hn : columnMap signs hj (Pi.single x 1) t = 0
    · rw [hn,mul_zero]
    · rw [if_neg (fun ht => ne (Seen.unique ⟨column_support signs hj hn,ht⟩ hy)), zero_mul]
  · have zero : x.output signs hj Q ⟨B,Y,Z⟩ = 0 :=
      Classical.byContradiction fun nz => h (output_support signs hj Q empty _ nz)
    rw [zero, Finset.sum_eq_zero, mul_zero]
    intro t _
    by_cases hn : columnMap signs hj (Pi.single x 1) t = 0
    · rw [hn,mul_zero]
    · rw [if_neg (fun ht => h ⟨t,column_support signs hj hn,ht⟩),zero_mul]

end Fourier.RectangleSchedule.Geometry.ColumnStart
