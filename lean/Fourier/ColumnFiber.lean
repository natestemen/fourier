import Fourier.ColumnTrace
import Fourier.ColumnNorm

/-!
# Norm of a geometric output sector

On a fixed sequence of output shapes, sum out the terminal tableau.
Every signed row strip contributes exactly one. The result retains
the original prefix distribution, with no independence assumption
on the incoming superposition.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge

private theorem sum_last {m n h : ℕ} {A : Shape m} {B : Shape n} {s : Orientation}
    (v : Valid s A.val B.val) (len : n = m+h) (le : m ≤ n)
    (F : Tableau B → ℂ) (f : Tableau A → ℂ)
    (on : ∀ T Y, Extends T Y → F Y = ((vector v len T Y ^ 2 : ℝ) : ℂ) * f T)
    (off : ∀ Y, (take Y le).1.val ≠ A.val → F Y = 0) :
    (∑ Y, F Y) = ∑ T, f T := by
  have one (Y : Tableau B) :
      F Y = ∑ T, ((vector v len T Y ^ 2 : ℝ) : ℂ) * f T := by
    have zero (T : Tableau A) (ne : take Y le ≠ ⟨A,T⟩) :
        ((vector v len T Y ^ 2 : ℝ) : ℂ) * f T = 0 := by
      have z : vector v len T Y = 0 := by
        by_contra nz
        exact ne (take_eq Y le T (vector_prefix v len T Y nz))
      simp [z]
    by_cases eq : (take Y le).1.val = A.val
    · have new : ∃ T, take Y le = ⟨A,T⟩ := by
        generalize take Y le = Z at eq ⊢
        rcases Z with ⟨D,U⟩
        have ed : D = A := Subtype.ext eq
        subst D
        exact ⟨U,rfl⟩
      obtain ⟨T,ht⟩ := new
      have pre := take_extends Y le
      rw [ht] at pre
      rw [Fintype.sum_eq_single T, on T Y pre]
      intro W ne
      apply zero
      rw [ht]
      simp [Ne.symm ne]
    · rw [off Y eq]
      exact (Finset.sum_eq_zero fun T _ => zero T (fun e =>
        eq (congrArg (fun z : SignedInduction.Path m => z.1.val) e))).symm
  simp_rw [one]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun T _ => ?_
  rw [← Finset.sum_mul, ← Complex.ofReal_sum, vector_norm, Complex.ofReal_one, one_mul]

namespace ColumnStart
variable {g : Geometry} {r q j i : ℕ} {x : g.ColumnStart r q j} {y : g.ColumnEnd r q j}
  (signs : g.Opposite r q) (hj : j < q) (eq : Unchanged r (column r j) x y)

def shapeAt (hi : i ≤ r) : Shape (x.count i) := ⟨y.emitted i,eq.emitted_size hi⟩

theorem reads_iff (hi : i < r) (U : Tableau (shapeAt eq (Nat.le_of_lt hi)))
    (Y : Tableau (shapeAt eq hi)) (pre : Extends U Y) :
    x.Reads y Y ↔ x.Reads y U := by
  have hu := take_eq Y (x.count_mono (Nat.le_succ i)) U pre
  constructor
  · intro he
    have hp := he.prev
    rwa [hu] at hp
  · intro he t ht
    rcases ht.eq_or_lt with h|h
    · subst t
      rw [take_full]
      rfl
    · have h₁ : t ≤ i := by omega
      rw [← RowPath.take_take Y (x.count_mono h₁) (x.count_mono (Nat.le_succ i)), hu]
      exact he t h₁

variable (f : SignedInduction.Path x.live.card → ℂ)

def density (hi : i ≤ r) {B : Shape (x.count i)} (Y : Tableau B) : ℂ :=
  let p := x.path signs hj i hi
  if x.Reads y Y then conj (p.emitted Y) * p.emitted Y * f (take Y p.grows) else 0

theorem density_step (hi : i < r) (U : Tableau (shapeAt eq (Nat.le_of_lt hi)))
    (Y : Tableau (shapeAt eq hi)) (pre : Extends U Y)
    (v : Valid (dualSign (g.sign (col j))) (y.emitted i) (y.emitted (i+1))) :
    density (y := y) signs hj f hi Y =
      ((vector (κ := shapeAt eq hi.le) (ν := shapeAt eq hi) v
        (show x.count (i+1) = x.count i + x.active i from rfl) U Y ^ 2 : ℝ) : ℂ) *
        density (y := y) signs hj f hi.le U := by
  let p := x.path signs hj i hi.le
  let e := x.count_mono (Nat.le_succ i)
  have hu := take_eq Y e U pre
  rw [density, density, reads_iff eq hi U Y pre]
  by_cases hU : x.Reads y U
  · rw [if_pos hU, if_pos hU, ← RowPath.take_take Y p.grows e, hu]
    have he : (x.path signs hj (i+1) hi).emitted Y =
        p.emitted U * (OpenCell.suffix (dualSign (g.sign (col j))) U Y : ℂ) := by
      change p.emitted (take Y e).2 *
        (OpenCell.suffix (dualSign (g.sign (col j))) (take Y e).2 Y : ℂ) = _
      rw [hu]
    rw [he, OpenCell.suffix_valid v, map_mul, Complex.conj_ofReal, Complex.ofReal_pow]
    dsimp only [p]
    ring!
  · rw [if_neg hU, if_neg hU, mul_zero]

theorem density_sum (hi : i ≤ r) :
    (∑ Y : Tableau (shapeAt eq hi), density (y := y) signs hj f hi Y) =
      ∑ T : Tableau (shapeAt eq (Nat.zero_le r)), f ⟨_,T⟩ := by
  induction i with
  | zero =>
    refine Finset.sum_congr rfl fun Y _ => ?_
    have rd : x.Reads y Y := by
      intro u hu
      obtain rfl : u = 0 := by omega
      rw [take_full]
      rfl
    rw [density, if_pos rd]
    change conj (1 : ℂ) * 1 * f (take Y (le_refl (x.count 0))) = _
    rw [map_one, one_mul, one_mul]
    exact congrArg f (take_full Y)
  | succ i ih =>
    have v : Valid (dualSign (g.sign (col j))) (y.emitted i) (y.emitted (i+1)) := by
      rw [← signs i hi j hj]
      exact (y.newLink hi).1
    rw [← ih (by omega)]
    apply sum_last (A := shapeAt eq (Nat.le_of_lt hi)) (B := shapeAt eq hi) v
      (show x.count (i+1) = x.count i + x.active i from rfl) (x.count_mono (Nat.le_succ i))
    · exact fun T Y pre => density_step signs hj eq f hi T Y pre v
    · intro Y ne
      rw [density, if_neg (fun he => ne he.prev.tip)]

end ColumnStart
end Fourier.RectangleSchedule.Geometry
