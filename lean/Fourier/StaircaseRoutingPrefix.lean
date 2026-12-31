import Fourier.StaircaseRoutingJoin
import Mathlib.Order.Interval.Finset.Fin

/-!
# Capacity and order after the physical gather

The source map is allowed to repeat an address. At a node the size limit
is the number of request slots. At a leaf the distinct operands are
weighted in decreasing order to put them in their prescribed positions.
-/

namespace Fourier.Staircase.Routing.Join
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Finset

variable {n k h d b l : ℕ} {B : Gather.Bank n k h d b} {x : Bits n}
    {slot : Fin l ↪ Fin (2^h)} {addr : Fin l → Fin (2^h)} {weight : Fin l → ℕ}

/-- Active entries in an expanded list of requests. Both padding and
repeated requests are permitted. All hypotheses concern immutable bits. -/
structure Requests (B : Gather.Bank n k h d b) (x : Bits n)
    (slot : Fin l ↪ Fin (2^h)) (addr : Fin l → Fin (2^h)) (weight : Fin l → ℕ) : Prop where
  zero : B.tape.values x B.z = false
  one : B.tape.values x B.one = true
  data : ∀ j, read B.tape (B.val (slot j)) x = weight j
  link : ∀ j i, B.tape.values x ∘ B.source (slot j) = B.tape.values x ∘ B.request i ↔
    addr j = i
  empty : ∀ j, (¬∃ i, slot i = j) → read B.tape (B.val j) x = 0
  positive : ∀ j, 0 < weight j
  widths : l * l < 2^b
  small : ∀ j, weight j ≤ l

namespace Requests
variable (a : Requests B x slot addr weight)

include a in
theorem score (i : Fin (2^h)) :
    priority B x i = ∑ j, if addr j = i then weight j else 0 := by
  unfold priority
  symm
  refine Fintype.sum_of_injective slot slot.injective _ _ ?_ ?_
  · intro j hj; simp [a.empty j hj]
  · intro j; simp [a.link,a.data]

include a in
theorem fit (i : Fin (2^h)) : priority B x i < 2^b := by
  rw [a.score]
  refine lt_of_le_of_lt ?_ a.widths
  have cap (j : Fin l) (_ : j ∈ univ) : (if addr j = i then weight j else 0) ≤ l := by
    split
    · exact a.small j
    · exact Nat.zero_le _
  simpa using sum_le_card_nsmul _ _ l cap

include a in
theorem hit (j : Fin l) : 0 < priority B x (addr j) := by
  rw [a.score]
  exact sum_pos' (fun _ _ => Nat.zero_le _) ⟨j,mem_univ _,by simpa using a.positive j⟩

include a in
theorem origin {i : Fin (2^h)} (pos : 0 < priority B x i) : ∃ j, addr j = i := by
  by_contra! no
  simp [a.score,no] at pos

/-- Physical order of the records in the padded bank. -/
def order (a : Requests B x slot addr weight) : Equiv.Perm (Fin (2^h)) where
  toFun i := ⟨route B x i,(route_lt B x a.zero i).mpr i.isLt⟩
  invFun i := ⟨(route B x).symm i,(route_lt B x a.zero _).mp (by simp)⟩
  left_inv i := Fin.ext ((route B x).symm_apply_apply i)
  right_inv i := Fin.ext ((route B x).apply_symm_apply i)

theorem descending : Antitone (priority B x ∘ a.order) := by
  intro i j ij
  rcases ij.eq_or_lt with e | lt
  · rw [e]
  · exact sorted B x a.zero a.one a.fit lt j.isLt

theorem compressed (j : Fin l) : (a.order.symm (addr j)).val < l := by
  let p := a.order.symm (addr j)
  have pos : 0 < priority B x (a.order p) := by simp [p,a.hit j]
  have sub : (Iic p).image a.order ⊆ univ.image addr := by
    intro i hi
    obtain ⟨u,hu,rfl⟩ := mem_image.mp hi
    obtain ⟨t,ht⟩ := a.origin (pos.trans_le (a.descending (mem_Iic.mp hu)))
    exact mem_image.mpr ⟨t,mem_univ _,ht⟩
  have h := (card_le_card sub).trans card_image_le
  rw [card_image_of_injective _ a.order.injective,Fin.card_Iic,card_univ,Fintype.card_fin] at h
  exact h

include a in
theorem distinct_score (inj : Function.Injective addr) (j : Fin l) :
    priority B x (addr j) = weight j := by
  rw [a.score,Finset.sum_eq_single j]
  · simp
  · intro i _ ne; exact if_neg (inj.ne ne)
  · simp

/-- The prefix at a leaf is in operand order, with no arbitrary tie choice. -/
theorem prescribed (inj : Function.Injective addr) (dec : StrictAnti weight) (j : Fin l) :
    (a.order.symm (addr j)).val = j.val := by
  let f (i : Fin l) : Fin l := ⟨(a.order.symm (addr i)).val,a.compressed i⟩
  have inc : StrictMono f := by
    intro i j ij
    by_contra! h
    have hi : a.order.symm (addr j) ≤ a.order.symm (addr i) := h
    have hh := a.descending hi
    simp only [Function.comp_apply,Equiv.apply_symm_apply,a.distinct_score inj] at hh
    exact (dec ij).not_ge hh
  have low : j.val ≤ (f j).val := by
    have sub : (Iio j).image f ⊆ Iio (f j) := by
      intro i hi
      obtain ⟨t,ht,rfl⟩ := mem_image.mp hi
      exact mem_Iio.mpr (inc (mem_Iio.mp ht))
    have h := card_le_card sub
    rwa [card_image_of_injective _ inc.injective,Fin.card_Iio,Fin.card_Iio] at h
  have high : (f j).val ≤ j.val := by
    have sub : Iio (f j) ⊆ (Iio j).image f := by
      intro i hi
      obtain ⟨t,rfl⟩ := (Finite.injective_iff_bijective.mp inc.injective).surjective i
      exact mem_image.mpr ⟨t,mem_Iio.mpr (inc.lt_iff_lt.mp (mem_Iio.mp hi)),rfl⟩
    have h := card_le_card sub
    rwa [card_image_of_injective _ inc.injective,Fin.card_Iio,Fin.card_Iio] at h
  exact high.antisymm low

include a in
/-- The actual record read by the leaf circuit, for every possible payload. -/
theorem read_operand (inj : Function.Injective addr) (dec : StrictAnti weight)
    {r : ℕ} (y : ℕ → Bits r) (j : Fin l) :
    (y ∘ route B x) j.val = y (addr j).val := by
  have e : ((route B x).symm (addr j).val) = j.val := a.prescribed inj dec j
  rw [Function.comp_apply,←e,Equiv.apply_symm_apply]

end Requests

/-- One public choice of the sum precision, including for the empty list. -/
theorem count_bits {l h : ℕ} (cap : l ≤ 2^h) : l*l < 2^(2*h+1) := by
  rw [pow_succ,two_mul,pow_add]
  have := Nat.mul_le_mul cap cap
  have hp : 0 < 2^h * (2:ℕ)^h := by positivity
  omega

end Fourier.Staircase.Routing.Join
