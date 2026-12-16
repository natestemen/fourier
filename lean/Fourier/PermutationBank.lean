import Fourier.DigitBatch

/-!
# Coherent preparation for a variable number of letters

A bank has s public slots. An m-bit register holds the size, interpreted
as at most s. This clamping makes the operation total on all bit strings.
Unused slots have radix one. Their amplitude is exactly on zero in the
ideal output, with no relative phase between different size sectors.
-/

namespace Fourier.CliffordT.Digit
open Boolean Boolean.Arithmetic Boolean.Compare Rotation Synthesis Equiv Factorial

structure Bank (n m s : ℕ) where
  slots : Fin s × Fin m ↪ Fin n
  sizeWord : Word m n
  apart : ∀ i j, sizeWord i ≠ slots j
  fits : s ≤ 2^m

namespace Bank
variable {n m s : ℕ} (a : Bank n m s)

def request (i : Fin s) : Request n m where
  digit := ⟨fun j => a.slots (i,j),fun _ _ e => (Prod.mk.inj (a.slots.injective e)).2⟩
  limit := a.sizeWord
  disjoint := fun j k => a.apart j (i,k)
  position := i.castLE a.fits

theorem separate (i j : Fin s) (h : i ≠ j) : (a.request i).Separate (a.request j) :=
  ⟨fun _ _ e => h (Prod.mk.inj (a.slots.injective e)).1,fun _ _ => (a.apart _ _).symm⟩

def size (x : Bits n) := min s (value (x ∘ a.sizeWord))
theorem size_le (x : Bits n) : a.size x ≤ s := min_le_left _ _

theorem range_eq (x : Bits n) (i : Fin s) :
    (a.request i).range x = radix (a.size x) i := by
  simp [Request.range,radix,Request.groupSize,request,size]

def Zero (x : Bits n) : Prop := ∀ j, x (a.slots j) = false
def Legal (x : Bits n) : Prop := ∀ i, (a.request i).rank x < radix (a.size x) i

instance (x : Bits n) : Decidable (a.Zero x) := by unfold Zero; infer_instance
instance (x : Bits n) : Decidable (a.Legal x) := by unfold Legal; infer_instance

def circuit (K : Routine) (p : ℕ) := Batch.word a.request K p (List.finRange s)
noncomputable def ideal (p : ℕ) := Batch.goal a.request p (List.finRange s)

theorem certified (K : Routine) (p : ℕ) :
    Block n (scratch m p) (a.circuit K p) (a.ideal p) (s * tol p)
      (s * ((1011000+K.slotCoefficient)*(m+p+1)^6)) := by
  have h := Batch.certified a.request K p (List.finRange s)
  rw [List.length_finRange] at h
  exact h.relax le_rfl (Nat.mul_le_mul_left _ (cost_bound _ _ _))

noncomputable section

def normalization (r : ℕ) : ℂ := 1/(Real.sqrt (r.factorial:ℝ):ℂ)

theorem initial_factor (x : Bits n) :
    Batch.factor a.request Request.initial (List.finRange s) x = if a.Zero x then 1 else 0 := by
  rw [Batch.factor,← Fin.prod_univ_def]
  split
  · next h =>
    apply Finset.prod_eq_one
    intro i _
    have he : (a.request i).ready m x := fun j _ => h (i,j)
    exact if_pos he
  · next h =>
    unfold Zero at h
    push Not at h
    obtain ⟨⟨i,j⟩,he⟩ := h
    refine Finset.prod_eq_zero (Finset.mem_univ i) (if_neg ?_)
    intro h
    have e : x (a.slots (i,j)) = false := h j j.isLt
    simp_all

theorem final_factor (x : Bits n) :
    Batch.factor a.request Request.uniform (List.finRange s) x =
      if a.Legal x then normalization (a.size x) else 0 := by
  rw [Batch.factor,← Fin.prod_univ_def]
  split
  · next h =>
    have e (i : Fin s) : (a.request i).uniform x = 1 / (Real.sqrt (radix (a.size x) i:ℝ):ℂ) := by
      rw [Request.uniform,range_eq,if_pos (h i)]
    simp_rw [e]
    rw [Finset.prod_div_distrib,Finset.prod_const_one,← Complex.ofReal_prod,
      ← Real.sqrt_prod _ (by intros; positivity)]
    have prod : (∏ i : Fin s, (radix (a.size x) i : ℝ)) = (a.size x).factorial := by
      exact_mod_cast bank_product (a.size_le x)
    rw [prod,normalization]
  · next h =>
    unfold Legal at h
    push Not at h
    obtain ⟨i,hi⟩ := h
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    rw [Request.uniform,range_eq,if_neg hi.not_gt]

variable (p : ℕ) (ψ : State (n+scratch m p+1)) (z : Bool) (F : Bits n → ℂ)

/-- One equality for every input size and every spectator amplitude,
not a separate circuit for each classical size. -/
theorem amplitudes (spectator : ∀ i, (a.request i).Independent F)
    (start : ∀ x, sample (scratch m p) ψ x z = if a.Zero x then F x else 0)
    (x : Bits n) :
    sample (scratch m p) (a.ideal p ψ) x z =
      if a.Legal x then normalization (a.size x) * F x else 0 := by
  have h (y : Bits n) : sample (scratch m p) ψ y z =
      Batch.factor a.request Request.initial (List.finRange s) y * F y := by
    rw [start,initial_factor]
    split <;> simp
  rw [ideal,Batch.exact_all a.request p _ (List.nodup_finRange _) a.separate ψ z F
    (fun i _ => spectator i) h,final_factor]
  split <;> simp

end
end Bank
end Fourier.CliffordT.Digit
