import Fourier.GridBlock

/-!
# Column sweep of the singleton grid

Compute a matrix entry by following two boundary words backwards to
the match. A valid continuation uses either a removable column of the
local orthogonal block or a unit detour. No representation matrix or
Fourier transform appears in the algorithm. This is a coefficient
description, with no gate count assigned to evaluating the sums.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Grid
open Contents

variable {n : ℕ}

/-- At a match, put exactly the new cell at the end of the current path. -/
def hit {μ : Shape n} {ν : Shape (n+1)} (h : μ.val ≤ ν.val) (Q : Tableau ν)
    (P : Tableau μ) : ℂ := if Q = addLast h P then (weight μ ν : ℂ) else 0

def cross {μ σ : Shape (n+1)} {ν : Shape (n+2)} (h : μ.val ≤ ν.val)
    (_g : σ.val ≤ ν.val) (a : Down μ) : ℝ :=
  if μ = σ then cell μ ⟨ν,h⟩ (some a) else 1

theorem cross_eq {μ σ : Shape (n+1)} {ν : Shape (n+2)}
    (h : μ.val ≤ ν.val) (g : σ.val ≤ ν.val) (a : Down μ) (l : a.val.val ≤ σ.val) :
    cross h g a = old h g a := by
  unfold cross
  split
  next he => subst σ; rw [old_same]; rfl
  next he => exact (detour h g he a l).symm

abbrev Kernel (n : ℕ) := {μ : Shape n} → {ν : Shape (n+1)} →
  μ.val ≤ ν.val → Tableau ν → Fin (n+1) → Tableau μ → ℂ

private def continueAt (K : Kernel n) {μ : Shape (n+1)} {ν : Shape (n+2)}
    (h : μ.val ≤ ν.val) (j : Fin (n+1)) (a : Σ d : Down μ, Tableau d.val)
    (b : Σ d : Down ν, Tableau d.val) : ℂ :=
  if l : a.1.val.val ≤ b.1.val.val then
    (cross h b.1.property a.1 : ℂ) * K l b.2 j a.2
  else 0

/-- Split the incoming and outgoing tableaux at their last steps. The
smaller tag is still live exactly when the crossing is not a match. -/
def extend (K : Kernel n) : Kernel (n+1) :=
  fun {μ ν} h Q i P => Fin.lastCases (hit h Q P) (fun j =>
    continueAt @K h j ((splitTableau μ).symm P) ((splitTableau ν).symm Q)) i

def kernel : (d : ℕ) → Kernel d
  | 0 => fun h Q _ P => hit h Q P
  | d + 1 => extend (@kernel d)

theorem kernel_eq : ∀ (d : ℕ) {μ : Shape d} {ν : Shape (d+1)} (h : μ.val ≤ ν.val)
    (Q : Tableau ν) (i : Fin (d+1)) (P : Tableau μ), kernel d h Q i P = oneBox h Q i P := by
  intro d
  induction d with
  | zero =>
    intro μ ν h Q i P
    rw [show i = Fin.last 0 by apply Fin.ext; simp, match_entry]
    rfl
  | succ d ih =>
    intro μ ν h Q i P
    cases i using Fin.lastCases with
    | last =>
      rw [kernel, extend, Fin.lastCases_last, match_entry]
      rfl
    | cast i =>
      obtain ⟨⟨⟨τ,k⟩,P⟩,rfl⟩ := (splitTableau μ).surjective P
      obtain ⟨⟨⟨σ,g⟩,Q⟩,rfl⟩ := (splitTableau ν).surjective Q
      simp only [kernel, extend, Fin.lastCases_castSucc, Equiv.symm_apply_apply]
      change (if l : τ.val ≤ σ.val then
        (cross h g ⟨τ,k⟩ : ℂ) * kernel d l Q i P else 0) =
          oneBox h (addLast g Q) i.castSucc (addLast k P)
      split
      next l =>
        rw [cross_eq h g ⟨τ,k⟩ l, old_eq h g ⟨τ,k⟩ l P, ih, old_entry k h l g]
      next bad => exact (no_path k h g bad P Q i).symm

private def evalAt (y : Fin (n+1) → Label n → ℂ) {ν : Shape (n+1)}
    (Q : Tableau ν) (b : Σ d : Down ν, Tableau d.val) : ℂ :=
  ∑ i, ∑ P, kernel n b.1.property Q i P * y i ⟨b.1.val,P,b.2⟩

/-- Sum over the tag and incoming path. The right tableau retains the
predecessor and the old right tableau. -/
def sweep (d : ℕ) (y : Fin (d+1) → Label d → ℂ) (a : Label (d+1)) : ℂ :=
  evalAt y a.2.1 ((splitTableau a.1).symm a.2.2)

theorem sweep_eq (y : Fin (n+1) → Label n → ℂ) : sweep n y = inductionStep n y := by
  funext a
  obtain ⟨ν,Q,R⟩ := a
  obtain ⟨⟨⟨μ,h⟩,T⟩,rfl⟩ := (splitTableau ν).surjective R
  simp only [sweep, Equiv.symm_apply_apply]
  simp only [evalAt, kernel_eq]
  exact (induction_step_apply y h Q T).symm

/-- Repeated singleton sweeps from the empty permutation. -/
def grid : (d : ℕ) → (GroupN d → ℂ) → Label d → ℂ
  | 0 => fun x _ => x 1
  | d+1 => fun x => sweep d fun i => grid d fun g => x (cosets d (i,g))

theorem grid_eq (x : GroupN n → ℂ) : grid n x = fourier n x := by
  induction n with
  | zero =>
    funext a
    obtain ⟨μ,P,Q⟩ := a
    have hc : Fintype.card (Tableau μ) = 1 :=
      Fintype.card_eq_one_iff.mpr ⟨Q, fun _ => Tableau.ext fun i => Fin.elim0 i⟩
    have hp : P = Q := Tableau.ext fun i => Fin.elim0 i
    rw [fourier_apply, Fintype.sum_eq_single 1 (fun g hg => (hg (Subsingleton.elim g 1)).elim)]
    simp [grid, hc, hp, (representation _).one]
  | succ d ih =>
    simp only [grid, sweep_eq]
    rw [← induction_step_fourier]
    apply congrArg (inductionStep d)
    funext i
    exact ih _

/-- A direct sum of grid algorithms with an untouched finite reference. -/
def gridColumn {R : Type} [Fintype R] (a : Input n R) : EuclideanSpace ℂ (Output n R) :=
  ∑ l : Label a.1.1.val, grid a.1.1.val (Pi.single a.1.2 1) l •
    EuclideanSpace.basisFun (Output n R) ℂ (⟨a.1.1,l⟩,a.2)

theorem gridColumn_eq {R : Type} [Fintype R] :
    gridColumn (n := n) (R := R) = column (canonical n) := by
  funext a
  simp only [gridColumn, grid_eq]
  rfl

end Fourier.Young.Grid
