import Fourier.EmptyColumn

/-!
# Exhaustion of the physical outputs of a geometric column

Each geometric sector carries its compressed squared amplitude times
the mass of the incoming vector. Distinct sectors are disjoint and
their masses exhaust the physical output, even when that vector is
unnormalized. The empty corner is a special case.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge

variable {g : Geometry} {r q j : ℕ}
  (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j)

def Seen (l : x.terminal) : Prop := Unchanged r (column r j) x y ∧ x.Reads y l.2.1

variable {x y} (signs : g.Opposite r q) (hj : j < q) (Q : Tableau (x.oldShape r))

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

/-- A column with the correct coefficients on each geometric sector.
The physical output need not be assumed supported on those sectors. -/
structure SectorData (x : g.ColumnStart r q j) (signs : g.Opposite r q) (hj : j < q)
    (Q : Tableau (x.oldShape r)) where
  out : x.terminal → ℂ
  wave : {B : Shape (x.count r)} → Tableau B → ℂ
  mass : ℂ
  total : (∑ l, conj (out l) * out l) = mass
  coeff : ∀ {y : g.ColumnEnd r q j}, Unchanged r (column r j) x y →
    ∀ {B : Shape (x.count r)} (Y Z : Tableau B), x.Reads y Y →
      out ⟨B,Y,Z⟩ = (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        (wave Y * columnMap signs hj (Pi.single x 1) y)
  norm : ∀ {y : g.ColumnEnd r q j} (eq : Unchanged r (column r j) x y),
    (∑ Y : Tableau (shapeAt eq le_rfl), if x.Reads y Y then conj (wave Y) * wave Y
      else 0) = mass

namespace SectorData
variable {signs hj Q} (d : x.SectorData signs hj Q)

theorem sector_mass (y : g.ColumnEnd r q j) :
    (∑ l : x.terminal, if x.Seen y l then
      conj (d.out l) * d.out l else 0) =
      d.mass * (conj (columnMap signs hj (Pi.single x 1) y) * columnMap signs hj (Pi.single x 1) y) := by
  by_cases eq : Unchanged r (column r j) x y
  · rw [Fintype.sum_sigma, Fintype.sum_eq_single (shapeAt eq le_rfl)]
    · rw [Fintype.sum_prod_type]
      let c := columnMap signs hj (Pi.single x 1) y
      let A := d.wave (B := shapeAt eq le_rfl)
      let D := Cut.rightAt (B := shapeAt eq le_rfl) (x.length_eq signs hj) (g.sign (col j)) Q
      have hx (Y : Tableau (shapeAt eq le_rfl)) :
          (∑ Z : Tableau (shapeAt eq le_rfl), if x.Seen y ⟨_,Y,Z⟩ then
            conj (d.out ⟨_,Y,Z⟩) * d.out ⟨_,Y,Z⟩ else 0) =
          (if x.Reads y Y then conj (A Y) * A Y else 0) * (conj c * c) := by
        by_cases hy : x.Reads y Y
        · rw [if_pos hy]
          have hz : (∑ Z, conj (D Z : ℂ) * (D Z : ℂ)) = 1 := right_norm signs hj Q eq
          conv_rhs => rw [← one_mul (conj (A Y) * A Y), ← hz, Finset.sum_mul, Finset.sum_mul]
          refine Finset.sum_congr rfl fun Z _ => ?_
          rw [if_pos (show x.Seen y ⟨_,Y,Z⟩ from ⟨eq,hy⟩),
            d.coeff eq Y Z hy]
          simp only [map_mul,D,A,c]
          ring
        · simp [Seen,hy]
      simp_rw [hx]
      rw [← Finset.sum_mul, show (∑ Y, if x.Reads y Y then conj (A Y) * A Y else 0) = d.mass
        from d.norm eq]
    · intro B ne
      apply Finset.sum_eq_zero
      intro u _
      exact if_neg fun h => ne (Subtype.ext (show B.val = y.emitted r from h.2.tip))
  · have z : columnMap signs hj (Pi.single x 1) y = 0 :=
      Classical.byContradiction fun nz => eq (column_support signs hj nz)
    simp [Seen,eq,z]

private theorem exhaustion {ι κ : Type} [Fintype ι] [Fintype κ] (F : ι → ℂ)
    (P : κ → ι → Prop) (uniq : ∀ {i a b}, P a i → P b i → a = b)
    {mass : ℂ} (total : (∑ i, conj (F i) * F i) = mass)
    (sectors : (∑ a, ∑ i, if P a i then conj (F i) * F i else 0) = mass)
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

theorem output_support (l : x.terminal) (nz : d.out l ≠ 0) : ∃ y, x.Seen y l := by
  refine exhaustion (d.out) x.Seen (fun a b => a.unique b)
    d.total ?_ l nz
  simp_rw [d.sector_mass]
  rw [← Finset.mul_sum,columnMap_norm,mul_one]

theorem expansion {B : Shape (x.count r)} (Y Z : Tableau B) :
    d.out ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ∑ y : g.ColumnEnd r q j,
          (if x.Reads y Y then d.wave Y else 0) *
            columnMap signs hj (Pi.single x 1) y := by
  by_cases h : ∃ y, x.Seen y ⟨B,Y,Z⟩
  · obtain ⟨y,hy⟩ := h
    rw [Fintype.sum_eq_single y, if_pos hy.2, d.coeff hy.1 Y Z hy.2]
    intro t ne
    by_cases hn : columnMap signs hj (Pi.single x 1) t = 0
    · rw [hn,mul_zero]
    · rw [if_neg (fun ht => ne (Seen.unique ⟨column_support signs hj hn,ht⟩ hy)), zero_mul]
  · have zero : d.out ⟨B,Y,Z⟩ = 0 :=
      Classical.byContradiction fun nz => h (d.output_support _ nz)
    rw [zero, Finset.sum_eq_zero, mul_zero]
    intro t _
    by_cases hn : columnMap signs hj (Pi.single x 1) t = 0
    · rw [hn,mul_zero]
    · rw [if_neg (fun ht => h ⟨t,column_support signs hj hn,ht⟩),zero_mul]

end SectorData

variable (empty : g.right = ⊥)

def closedData (x : g.ColumnStart r q j) (Q : Tableau (x.oldShape r)) (e : g.right = ⊥) :
    x.SectorData signs hj Q where
  out := x.output signs hj Q
  wave := fun Y => (x.path signs hj r le_rfl).emitted Y
  mass := 1
  total := x.output_norm signs hj Q
  coeff := fun {_} eq {_} Y Z hy => output_at signs hj Q eq e Y Z hy
  norm := fun eq => emitted_mass signs hj eq e

include empty in
theorem sector_mass (y : g.ColumnEnd r q j) :
    (∑ l : x.terminal, if x.Seen y l then
      conj (x.output signs hj Q l) * x.output signs hj Q l else 0) =
      conj (columnMap signs hj (Pi.single x 1) y) * columnMap signs hj (Pi.single x 1) y :=
  by simpa only [closedData,one_mul] using (closedData signs hj x Q empty).sector_mass y

include empty in
theorem output_support (l : x.terminal) (nz : x.output signs hj Q l ≠ 0) : ∃ y, x.Seen y l :=
  (closedData signs hj x Q empty).output_support l nz

include empty in
theorem expansion {B : Shape (x.count r)} (Y Z : Tableau B) :
    x.output signs hj Q ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ∑ y : g.ColumnEnd r q j,
          (if x.Reads y Y then (x.path signs hj r le_rfl).emitted Y else 0) *
            columnMap signs hj (Pi.single x 1) y :=
  (closedData signs hj x Q empty).expansion Y Z

end Fourier.RectangleSchedule.Geometry.ColumnStart
