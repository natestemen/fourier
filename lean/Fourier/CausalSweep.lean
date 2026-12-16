import Fourier.Exterior

/-!
# A sweep controlled by the available letters

At step i, earlier output letters and later input letters are spectators.
The current input is replaced by the current output. These controls can
change the local matrix arbitrarily. Summing out the last k positions
first proves orthogonality for the entire ordered-word space.
-/

noncomputable section
namespace Fourier.CausalSweep
open scoped Classical Matrix ComplexConjugate

variable {α β : Type} {k : ℕ}

abbrev Controls (α β : Type) (k : ℕ) :=
  (Fin k → β) → (Fin k → α) → Fin k → Matrix β α ℂ

def Causal (U : Controls α β k) : Prop :=
  ∀ q q' p p' i, (∀ j, j < i → q j = q' j) → (∀ j, i < j → p j = p' j) →
    U q p i = U q' p' i

def network (U : Controls α β k) : Matrix (Fin k → β) (Fin k → α) ℂ :=
  Matrix.of fun q p => ∏ i, U q p i (q i) (p i)

variable (U : Controls α β (k+1)) (a₀ : α) (b₀ : β)

def tail (b : β) : Controls α β k :=
  fun q p i => U (Fin.cons b q) (Fin.cons a₀ p) i.succ

def head (p : Fin k → α) : Matrix β α ℂ :=
  U (fun _ => b₀) (Fin.cons a₀ p) 0

theorem causal_tail (c : Causal U) (b : β) : Causal (tail U a₀ b) := by
  intro q q' p p' i hq hp
  apply c
  · intro j hj
    cases j using Fin.cases with
    | zero => rfl
    | succ j => exact hq j (Fin.succ_lt_succ_iff.mp hj)
  · intro j hj
    cases j using Fin.cases with
    | zero => exact (Fin.not_lt_zero _ hj).elim
    | succ j => exact hp j (Fin.succ_lt_succ_iff.mp hj)

theorem network_cons (c : Causal U) (a : α) (b : β) (q : Fin k → β) (p : Fin k → α) :
    network U (Fin.cons b q) (Fin.cons a p) =
      head U a₀ b₀ p b a * network (tail U a₀ b) q p := by
  rw [network, Matrix.of_apply, Fin.prod_univ_succ]
  have e : U (Fin.cons b q) (Fin.cons a p) 0 = head U a₀ b₀ p := by
    apply c
    · exact fun j h => (Fin.not_lt_zero j h).elim
    · intro j hj
      cases j using Fin.cases with
      | zero => exact (lt_irrefl _ hj).elim
      | succ j => rfl
  rw [e]
  refine congrArg (head U a₀ b₀ p b a * ·) ?_
  apply Finset.prod_congr rfl
  intro j _
  have g : U (Fin.cons b q) (Fin.cons a p) j.succ = tail U a₀ b q p j := by
    apply c
    · exact fun _ _ => rfl
    · intro i hi
      cases i using Fin.cases with
      | zero => exact (Fin.not_lt_zero _ hi).elim
      | succ i => rfl
  rw [g]
  rfl

variable [Fintype β]

private theorem sum_cons (f : (Fin (k+1) → β) → ℂ) :
    ∑ w, f w = ∑ b : β, ∑ w : Fin k → β, f (Fin.cons b w) := by
  rw [← (Fin.consEquiv (fun _ : Fin (k+1) => β)).sum_comp f, Fintype.sum_prod_type]
  rfl

private theorem cons_eq (a a' : α) (p p' : Fin k → α) :
    (Fin.cons a p : Fin (k+1) → α) = Fin.cons a' p' ↔ a = a' ∧ p = p' := by
  constructor
  · intro h
    exact ⟨congrFun h 0, funext fun i => congrFun h i.succ⟩
  · rintro ⟨rfl,rfl⟩
    rfl

include a₀ b₀ in
theorem columns [DecidableEq α] (V : Controls α β k) (c : Causal V)
    (h : ∀ q p i, (V q p i)ᴴ * V q p i = 1) :
    (network V)ᴴ * network V = 1 := by
  induction k with
  | zero =>
    ext s t
    have he : s = t := Subsingleton.elim _ _
    simp [network, Matrix.mul_apply, Matrix.one_apply, he]
  | succ k ih =>
    ext s t
    obtain ⟨⟨a,p⟩,rfl⟩ := (Fin.consEquiv (fun _ : Fin (k+1) => α)).surjective s
    obtain ⟨⟨a',p'⟩,rfl⟩ := (Fin.consEquiv (fun _ : Fin (k+1) => α)).surjective t
    change ((network V)ᴴ * network V) (Fin.cons a p) (Fin.cons a' p') =
      (1 : Matrix (Fin (k+1) → α) (Fin (k+1) → α) ℂ) (Fin.cons a p) (Fin.cons a' p')
    rw [Matrix.mul_apply, Matrix.one_apply, sum_cons]
    simp only [cons_eq]
    have aux (b : β) :
        (∑ q : Fin k → β, (network V)ᴴ (Fin.cons a p) (Fin.cons b q) *
          network V (Fin.cons b q) (Fin.cons a' p')) =
        (star (head V a₀ b₀ p b a) * head V a₀ b₀ p' b a') *
          (if p = p' then 1 else 0) := by
      have hx := congrArg (fun M => M p p') (ih (tail V a₀ b) (causal_tail V a₀ c b)
        (fun q w i => h (Fin.cons b q) (Fin.cons a₀ w) i.succ))
      simp only [Matrix.mul_apply, Matrix.one_apply] at hx
      rw [← hx, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro q _
      simp only [Matrix.conjTranspose_apply, network_cons V a₀ b₀ c, star_mul]
      ring
    simp only [aux]
    by_cases hp : p = p'
    · subst p'
      have hh := congrArg (fun M => M a a')
        (show (head V a₀ b₀ p)ᴴ * head V a₀ b₀ p = 1 from h _ _ _)
      simpa [Matrix.mul_apply, Matrix.one_apply] using hh
    · simp [hp]

end Fourier.CausalSweep
