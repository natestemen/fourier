import Fourier.PrimaryScored

/-!
# Parity of one physical pending column

The number of hits in either exchanged band is its increase in length
across this column. Canonically sorting the pending slots changes the
column sign by the product of the two hit counts, independently of
the placements inside each row.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Finset RectangleSchedule.Geometry.ColumnStart Strip
variable {m k r : ℕ} {A B : Series m r} {X Y : Series (m+k) r} {Z : Plan r}
  {b : Mask m k}

def crosses (U : Plan m) (V : Plan (m+k)) := (V.x - U.x) * (V.y - U.y)

theorem two_priors (b : Mask m k) (p : GroupN k) {t : ℕ} (hi : t ≤ m+k) :
    prior (slot b) t + prior (fun i => tailSlots b (p i)) t = t := by
  have h : (∑ i : Fin (m+k), if i.val < t then 1 else 0) = t := by
    rw [← sum_filter,sum_const,smul_eq_mul,mul_one]
    rcases hi.eq_or_lt with e|lt
    · subst t
      simp
    · let a : Fin (m+k) := ⟨t,lt⟩
      rw [show univ.filter (fun i : Fin (m+k) => i.val < t) = Iio a by
        ext; simp only [mem_filter,mem_univ,true_and,mem_Iio];rfl,Fin.card_Iio]
  rw [← Equiv.sum_comp (base b),Fin.sum_univ_add] at h
  simp only [prior,card_eq_sum_ones,sum_filter]
  conv_rhs => rw [← h]
  congr 1
  exact Equiv.sum_comp p (fun i => if (tailSlots b i).val < t then 1 else 0)

theorem cross_count (s : RowMask A X b) (Z : Plan r) (p : GroupN k) :
    let T := (X.physical Z).onList (fun i => tailSlots b (p i))
    T.x * T.y = crosses (A.physical Z) (X.physical Z) := by
  let V := X.physical Z
  rw [← s.plan Z]
  intro T
  have e₁ := two_priors b p (V.ab.trans (V.bc.trans V.fit))
  have e₂ := two_priors b p (V.bc.trans V.fit)
  have e₃ := two_priors b p V.fit
  have a := prior_mono (slot b) V.ab
  have c := prior_mono (slot b) V.bc
  have d := V.ab
  have e := V.bc
  change ((V.onList _).x * (V.onList _).y) = crosses (V.onList _) V
  simp only [Plan.x,Plan.y,crosses,Plan.onList]
  congr 1 <;> omega

theorem names_shift (P : Plan (m+k)) {p q : GroupN k}
    (first : StrictMono (fun i => tailSlots b (p⁻¹ i)))
    (second : StrictMono (fun i => tailSlots (move P.perm b) (q⁻¹ i))) :
    q = (P.onList (fun i => tailSlots b (p⁻¹ i))).perm * p := by
  let z := (P.onList (fun i => tailSlots b (p⁻¹ i))).perm * p
  have canonical : StrictMono (fun i => tailSlots (move P.perm b) (z⁻¹ i)) := by
    simp only [z,mul_inv_rev,Perm.mul_apply,tail_move]
    exact P.sorted (f := fun i => tailSlots b (p⁻¹ i)) first
  have inc : StrictMono (q * z⁻¹ : GroupN k) := by
    intro i j ij
    apply second.lt_iff_lt.mp
    change tailSlots _ (q⁻¹ (q (z⁻¹ i))) < tailSlots _ (q⁻¹ (q (z⁻¹ j)))
    rw [show q⁻¹ (q (z⁻¹ i)) = z⁻¹ i from q.symm_apply_apply _,
      show q⁻¹ (q (z⁻¹ j)) = z⁻¹ j from q.symm_apply_apply _]
    exact canonical ij
  have e : q * z⁻¹ = 1 := Equiv.ext fun i => le_antisymm (inc.le_id i) (inc.id_le i)
  exact mul_inv_eq_one.mp e

theorem names_sign (s : RowMask A X b) (Z : Plan r) {p q : GroupN k}
    (first : StrictMono (fun i => tailSlots b (p⁻¹ i)))
    (second : StrictMono (fun i => tailSlots (move (X.physical Z).perm b) (q⁻¹ i))) :
    Orientation.vertical.character q =
      (-1 : ℝ)^crosses (A.physical Z) (X.physical Z) * Orientation.vertical.character p := by
  rw [names_shift _ first second]
  simp only [Orientation.character,Perm.sign_mul,Plan.sign,
    cross_count s Z p⁻¹]
  change (((-1 : ℤ) ^ _ * (Perm.sign p : ℤ) : ℤ) : ℝ) = _
  rw [Int.cast_mul,Int.cast_pow,Int.cast_neg,Int.cast_one]

end Fourier.Young.Cut.Panel
