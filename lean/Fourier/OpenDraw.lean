import Fourier.OpenShuffle

/-!
# Reversible choices for one pending column

Choose one position at each matched row, then a permutation of the
column slots. The deletion mask records those choices injectively.
The signed amplitudes are products of the actual single-star weights
and one normalized character. No tableau amplitudes enter these draws.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Edge Contents Young Young.SignedInduction DiagramWindow InputStrip Strip

variable {r q i j m n k : ℕ} {g : Geometry}
  (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

abbrev stage (i : ℕ) (hi : i ≤ r) := (x.path s hj i hi).input (x.startVec hj)

def draw : (i : ℕ) → (hi : i ≤ r) → (x.stage s hj i hi).Index → ℝ
  | 0, _, _ => 1
  | i+1, hi, a =>
    let z : (x.stage s hj i (Nat.le_of_lt hi)).Index × Placement (x.oldLength i) (x.active i) := a
    z.2.weight (g.sign (row i)) * draw i (Nat.le_of_lt hi) z.1

theorem draw_test (hi : i ≤ r) (F : GroupN (x.count i) → ℂ) :
    x.history hj i hi F =
      ∑ z, (x.draw s hj i hi z : ℂ) * F ((x.stage s hj i hi).perm z) := by
  induction i with
  | zero =>
    change _ = ∑ _ : Unit, ((1 : ℝ) : ℂ) * F 1
    simp [history]
  | succ i ih =>
    let h := Nat.le_of_lt hi
    change _ = ∑ z : (x.stage s hj i h).Index × Placement (x.oldLength i) (x.active i),
      ((z.2.weight (g.sign (row i)) * x.draw s hj i h z.1 : ℝ) : ℂ) *
        F (Placement.run (x.fit hj h) (x.oldLen hi) ((x.stage s hj i h).perm z.1) z.2)
    rw [history,Law.push,Fintype.sum_prod_type,Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [ih h,Finset.mul_sum]
    simp only [Complex.ofReal_mul,mul_assoc]

theorem draw_mass (hi : i ≤ r) : (∑ z, (x.draw s hj i hi z)^2) = 1 := by
  induction i with
  | zero => change (∑ _ : Unit, (1 : ℝ)^2) = 1; simp
  | succ i ih =>
    let h := Nat.le_of_lt hi
    change (∑ z : (x.stage s hj i h).Index × Placement (x.oldLength i) (x.active i),
      (z.2.weight (g.sign (row i)) * x.draw s hj i h z.1)^2) = 1
    rw [Fintype.sum_prod_type]
    simp only [mul_pow,← Finset.sum_mul,Placement.weight_norm _ (x.hit hi),one_mul]
    exact ih h

abbrev Choices := (x.stage s hj r le_rfl).Index × GroupN (g.capacity (col j))

def record (z : x.Choices s hj) : Young.Cut.Mask (x.old r).card (g.capacity (col j)) :=
  Young.Cut.rename ((Young.Cut.tailBand _ _).embed z.2)
    (Young.Cut.readMask (x.length_eq s hj) ((x.stage s hj r le_rfl).perm z.1))

theorem record_injective : Function.Injective (x.record s hj) :=
  ColumnInput.mask_injective _ ((x.path s hj r le_rfl).separated _
    (ColumnInput.initial_separated _ _ _ _)) (x.length_eq s hj)

def weight (z : x.Choices s hj) : ℝ :=
  x.draw s hj r le_rfl z.1 *
    ((g.sign (col j)).character z.2 / Real.sqrt ((g.capacity (col j)).factorial : ℝ))

private theorem signed_norm (d : Orientation) (k : ℕ) :
    (∑ p : GroupN k, (d.character p / Real.sqrt (k.factorial : ℝ))^2) = 1 := by
  have hf : (0:ℝ) < k.factorial := by positivity
  have hc (p : GroupN k) : d.character p ^ 2 = 1 := by
    rw [sq]
    convert Young.Cut.character_cancel d p using 2
    cases d <;> simp [Orientation.character]
  simp [div_pow,hc,Real.sq_sqrt hf.le,GroupN,Fintype.card_perm,hf.ne']

theorem weight_mass : (∑ z, (x.weight s hj z)^2) = 1 := by
  rw [Fintype.sum_prod_type]
  simp only [weight,mul_pow,← Finset.mul_sum,signed_norm,mul_one,draw_mass]

theorem assignment_sum (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    x.assignment s hj b = ∑ z, if x.record s hj z = b then (x.weight s hj z : ℂ) else 0 := by
  rw [assignment,Law.mask,draw_test x s hj,Fintype.sum_prod_type]
  simp only [Young.Cut.assignment,Complex.ofReal_sum,Finset.mul_sum,apply_ite Complex.ofReal,
    Complex.ofReal_zero,mul_ite,mul_zero,record,weight,Complex.ofReal_mul]

theorem assignment_record (z : x.Choices s hj) :
    x.assignment s hj (x.record s hj z) = (x.weight s hj z : ℂ) := by
  rw [assignment_sum]
  simp [(x.record_injective s hj).eq_iff]

theorem assignment_outside (b : Young.Cut.Mask (x.old r).card (g.capacity (col j)))
    (h : b ∉ Set.range (x.record s hj)) : x.assignment s hj b = 0 := by
  rw [assignment_sum]
  exact Finset.sum_eq_zero fun a _ => if_neg fun e => h ⟨a,e⟩

theorem assignment_mass :
    (∑ b, conj (x.assignment s hj b) * x.assignment s hj b) = 1 := by
  rw [← Complex.ofReal_one,← x.weight_mass s hj,Complex.ofReal_sum]
  symm
  refine Fintype.sum_of_injective _ (x.record_injective s hj) _ _ ?_ ?_
  · intro b h
    rw [assignment_outside _ _ _ b h,mul_zero]
  · intro z
    rw [assignment_record,Complex.conj_ofReal,sq,Complex.ofReal_mul]

private theorem slot_square {k h : ℕ} (d : Orientation) (u v : Placement k h) :
    u.weight d ^ 2 = v.weight d ^ 2 := by
  cases u <;> cases v
  · rfl
  · simp only [Placement.weight,div_pow,← pow_mul]
    simp only [Nat.mul_comm _ 2,pow_mul]
    cases d <;> simp [Orientation.phase]

theorem draw_square (hi : i ≤ r) (u v : (x.stage s hj i hi).Index) :
    x.draw s hj i hi u ^ 2 = x.draw s hj i hi v ^ 2 := by
  induction i with
  | zero => rfl
  | succ i ih =>
    let h := Nat.le_of_lt hi
    let a : (x.stage s hj i h).Index × Placement (x.oldLength i) (x.active i) := u
    let b : (x.stage s hj i h).Index × Placement (x.oldLength i) (x.active i) := v
    change (a.2.weight (g.sign (row i)) * x.draw s hj i h a.1)^2 =
      (b.2.weight (g.sign (row i)) * x.draw s hj i h b.1)^2
    rw [mul_pow,mul_pow,slot_square _ a.2 b.2,ih h a.1 b.1]

theorem weight_square (z : x.Choices s hj) :
    (Fintype.card (x.Choices s hj) : ℝ) * (x.weight s hj z)^2 = 1 := by
  have hc (d : Orientation) (p : GroupN (g.capacity (col j))) : d.character p ^ 2 = 1 := by
    rw [sq]
    convert Young.Cut.character_cancel d p using 2
    cases d <;> simp [Orientation.character]
  have e (t : x.Choices s hj) : x.weight s hj t ^ 2 = x.weight s hj z ^ 2 := by
    rw [weight,weight,mul_pow,mul_pow,div_pow,div_pow,hc,hc,x.draw_square s hj _ t.1 z.1]
  have h := x.weight_mass s hj
  simp only [e,Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at h
  exact h

theorem weight_ne (z : x.Choices s hj) : x.weight s hj z ≠ 0 := by
  intro e
  have h := x.weight_square s hj z
  simp [e] at h

theorem assignment_iff (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    x.assignment s hj b ≠ 0 ↔ ∃! z, x.record s hj z = b := by
  constructor
  · intro h
    obtain ⟨z,hz⟩ := Classical.byContradiction
      (show b ∉ Set.range (x.record s hj) → False from fun q => h (x.assignment_outside s hj b q))
    exact ⟨z,hz,fun t ht => x.record_injective s hj (ht.trans hz.symm)⟩
  · rintro ⟨z,rfl,_⟩
    rw [assignment_record]
    exact_mod_cast x.weight_ne s hj z

end Fourier.RectangleSchedule.Geometry.ColumnStart
