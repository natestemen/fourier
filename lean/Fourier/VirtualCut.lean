import Fourier.Matching
import Fourier.GridSweep
import Fourier.Covariance

/-!
# Prefix cancellation on a straight, uncompressed cut

The cut has an explicit basis of a live matching and two tableaux. The
suffix and its inverse below use only the remaining induction steps.
Conjugating the cut action by this pair implements the full Young action
on one index while leaving the other index unchanged. No projection
onto the final shape is made during either pass.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut
open Contents

variable {n k : ℕ}

abbrev Space (n k : ℕ) := Mask n k → Label n → ℂ

/-- Process only the first n columns. The remaining columns are named
by deletion ranks. -/
def front (n k : ℕ) : (GroupN (n+k) → ℂ) ≃ₗ[ℂ] Space n k where
  toFun x a := fourier n (fun p => x (pack n k (a,p)))
  invFun y g := (fourier n).symm (y ((pack n k).symm g).1) ((pack n k).symm g).2
  left_inv x := by
    funext g
    obtain ⟨⟨a,p⟩,rfl⟩ := (pack n k).surjective g
    simp only [Equiv.symm_apply_apply, LinearEquiv.symm_apply_apply]
  right_inv y := by
    funext a
    simp only [Equiv.symm_apply_apply, LinearEquiv.apply_symm_apply]
  map_add' x y := by
    funext a
    exact map_add (fourier n) (fun p => x (pack n k (a,p))) (fun p => y (pack n k (a,p)))
  map_smul' c x := by
    funext a
    exact map_smul (fourier n) c (fun p => x (pack n k (a,p)))

theorem front_apply (x : GroupN (n+k) → ℂ) (a : Mask n k) :
    front n k x a = fourier n (fun p => x (pack n k (a,p))) := rfl

theorem front_parseval (x y : GroupN (n+k) → ℂ) :
    (∑ a, ∑ l, conj (front n k x a l) * front n k y a l) = ∑ g, conj (x g) * y g := by
  rw [← Equiv.sum_comp (pack n k), Fintype.sum_prod_type]
  simp_rw [front_apply, parseval]

/-- Forward pass through exactly k singleton sweeps. -/
def suffix (n : ℕ) : (k : ℕ) → Space n k → Label (n+k) → ℂ
  | 0 => fun y => y ()
  | k+1 => fun y => Grid.sweep (n+k) fun i => suffix n k (fun a => y (i,a))

/-- Reverse only those k steps. -/
def reverse (n : ℕ) : (k : ℕ) → (Label (n+k) → ℂ) → Space n k
  | 0 => fun y _ => y
  | k+1 => fun y a => reverse n k ((inductionStep (n+k)).symm y a.1) a.2

theorem suffix_reverse (y : Label (n+k) → ℂ) : suffix n k (reverse n k y) = y := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [suffix, reverse, ih, Grid.sweep_eq, LinearEquiv.apply_symm_apply]

theorem reverse_suffix (y : Space n k) : reverse n k (suffix n k y) = y := by
  induction k with
  | zero =>
    funext a
    cases a
    rfl
  | succ k ih =>
    funext a
    obtain ⟨i,a⟩ := (show Fin (n+k+1) × Mask n k from a)
    simp only [suffix, reverse, Grid.sweep_eq, LinearEquiv.symm_apply_apply, ih]

theorem factorization (x : GroupN (n+k) → ℂ) :
    suffix n k (front n k x) = fourier (n+k) x := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [suffix, Grid.sweep_eq]
    refine Eq.trans ?_ (induction_step_fourier (n := n+k) x)
    apply congrArg (inductionStep (n+k))
    funext i
    exact ih (fun p => x (cycle i * fixLast p))

theorem suffix_parseval (x y : Space n k) :
    (∑ l, conj (suffix n k x l) * suffix n k y l) = ∑ a, ∑ l, conj (x a l) * y a l := by
  obtain ⟨u,rfl⟩ := (front n k).surjective x
  obtain ⟨v,rfl⟩ := (front n k).surjective y
  rw [factorization, factorization, parseval, front_parseval]

/-- The left action acts on the first tableau, retaining the entire second one. -/
def left (g : GroupN n) (x : Label n → ℂ) (l : Label n) : ℂ :=
  ∑ S : Tableau l.1, ((representation n).rep l.1 g l.2.1 S : ℂ) * x ⟨l.1,S,l.2.2⟩

theorem fourier_left (g : GroupN n) (x : GroupN n → ℂ) :
    fourier n (fun p => x (g⁻¹ * p)) = left g (fourier n x) := by
  funext l
  obtain ⟨μ,P,Q⟩ := l
  have e : (fun p => x (g⁻¹ * p)) = x ∘ (route g 1).symm := by
    funext p
    obtain ⟨q,rfl⟩ := (route g 1).surjective p
    rw [Function.comp_apply, Equiv.symm_apply_apply]
    simp [route_apply]
  rw [e, covariance]
  rw [Fintype.sum_eq_single Q]
  · simp [left, (representation _).one]
  · intro T ne
    simp [(representation _).one, Ne.symm ne]

/-- Pull back by the motion of the matching. At the source, apply
the *forward* active-rank permutation to the active tableau. -/
def action (g : GroupN (n+k)) (y : Space n k) : Space n k :=
  fun a => left (rank g⁻¹ a)⁻¹ (y (move g⁻¹ a))

theorem action_at (g : GroupN (n+k)) (y : Space n k) (a : Mask n k) :
    action g y (move g a) = left (rank g a) (y a) := by
  rw [action, (undo g a).1, (undo g a).2, inv_inv]

theorem intertwine (g : GroupN (n+k)) (x : GroupN (n+k) → ℂ) :
    action g (front n k x) = front n k (fun p => x (g⁻¹ * p)) := by
  funext a
  rw [action, front_apply, ← fourier_left, front_apply, inv_inv]
  simp_rw [relabel]

/-- Conjugate the action by the suffix alone, on arbitrary amplitudes. -/
theorem cancel (g : GroupN (n+k)) (z : Label (n+k) → ℂ) :
    suffix n k (action g (reverse n k z)) = left g z := by
  obtain ⟨x,rfl⟩ := (fourier (n+k)).surjective z
  rw [← factorization, reverse_suffix, intertwine, factorization, factorization, fourier_left]

end Fourier.Young.Cut
