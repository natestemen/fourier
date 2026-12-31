import Fourier.StaircasePortLoss

/-!
# A product form of the transposition sign

The apparent quadratic term in the number of stars contributes just
one constant and a weight per star. This identity also works without
the promise that the number of stars is at most one.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Tail
open Finset DiagramWindow VerticalPhase Exterior Exterior.Split

def χ (z : ℤ) : ℂ := ((VerticalPhase.sign z : ℤ) : ℂ)

theorem add (a b : ℤ) : χ (a+b) = χ a * χ b := by
  have e : VerticalPhase.sign (a+b) = VerticalPhase.sign a * VerticalPhase.sign b := zpow_add _ _ _
  simp [χ,e]

theorem sq (a : ℤ) : χ a * χ a = 1 := by
  rcases Int.units_eq_one_or (VerticalPhase.sign a) with e | e <;> simp [χ,e]

theorem nat (a : ℕ) : χ (a : ℤ) = (-1:ℂ)^a := by
  induction a with
  | zero => simp [χ,VerticalPhase.sign]
  | succ a ih =>
    have e : VerticalPhase.sign 1 = -1 := zpow_one _
    rw [Nat.cast_succ,add,ih,pow_succ]
    simp [χ,e]

theorem twice (a b : ℤ) : χ (a+b+b) = χ a := by rw [add,add,mul_assoc,sq,mul_one]

theorem drop (a b : ℤ) : χ (a-b) = χ (a+b) := by
  rw [← twice (a-b) b,sub_add_cancel]

theorem norm (a : ℤ) : ‖χ a‖ = 1 := by
  rcases Int.units_eq_one_or (VerticalPhase.sign a) with e | e <;> simp [χ,e]

theorem distribute {I : Type} (s : Finset I) (f : I → ℤ) :
    χ (∑ i ∈ s, f i) = ∏ i ∈ s, χ (f i) := by
  induction s using Finset.induction_on with
  | empty => simp [χ,VerticalPhase.sign]
  | insert i s hi ih => rw [sum_insert hi,prod_insert hi,add,ih]

theorem split_sum {F A B : Type} [Fintype F] [LinearOrder F] [LinearOrder A] [LinearOrder B]
    {h : ℕ} (e : (F ⊕ A) ≃ B) (P : Full e h) (f : B → ℤ) :
    (∑ i, f (word P.val i)) =
      (∑ j : F, f (e (.inl j))) + ∑ i, f (e (.inr (word (Split.strip e P) i))) := by
  rw [← Equiv.sum_comp ((Split.positions (fits e P)).trans (shuffle e P)) (fun i => f (word P.val i))]
  simp only [Equiv.trans_apply,shuffle_at,Fintype.sum_sum_type]
  rfl

def col (B : Counts) (h : ℕ) (p : Option ℤ) : ℤ :=
  (h:ℤ) * flag (p = none) + p.elim 0 B.ge

theorem stars (m : ℕ) (h : ℤ) :
    χ ((1 + (m : ℤ))*(h-m)) = χ (h+h*m) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Nat.cast_succ,show (1 + ((m:ℤ)+1))*(h-(m+1)) =
        (1+m)*(h-m) + h - (m+1) - (m+1) by ring,
      show h+h*((m:ℤ)+1) = (h+h*m)+h by ring]
    rw [sub_eq_add_neg, sub_eq_add_neg (_ + h),twice,add,ih,add (h+h*m)]

theorem star_sum {h : ℕ} (p : Fin h → Option ℤ) :
    (∑ i, flag (p i = none)) = (VerticalPhase.count p : ℤ) := by
  simp only [flag,← sum_filter,sum_const,nsmul_eq_mul,mul_one,VerticalPhase.count]

theorem reduce_col {h : ℕ} (B : Counts) (p : Fin h → Option ℤ) :
    χ ((1 + (VerticalPhase.count p : ℤ))*((h:ℤ)-VerticalPhase.count p) +
      ∑ i, (p i).elim 0 B.ge) = χ (h + ∑ i, col B h (p i)) := by
  unfold col
  rw [sum_add_distrib,← mul_sum,star_sum,← add_assoc,add,stars,add (h+h*(VerticalPhase.count p:ℤ))]

end Fourier.Staircase.Port.Tail
