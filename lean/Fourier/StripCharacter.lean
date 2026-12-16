import Fourier.StripAction
import Fourier.PanelPhase

/-!
# The virtual suffix with a signed strip on the spectator index

Embed an interval permutation into the ambient symmetric group. The
column vector built from the signed word coefficients transforms by
its character. The pending phase rule thus applies to it directly.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Strip
open Equiv Contents Young Triangular

variable {n h k : ℕ} {q : Fin h → ℝ}

def Orientation.character : Orientation → GroupN h → ℝ
  | .vertical => fun p => ((Perm.sign p : ℤ) : ℝ)
  | .horizontal => fun _ => 1

namespace Interval

variable (A : Interval n h) (s : Orientation) (u : Word.W n)

def embed : GroupN h →* GroupN n :=
  Perm.extendDomainHom (Equiv.ofInjective A.slot A.inj)

theorem embed_swap (i j : Fin h) :
    A.embed (swap i j) = swap (A.slot i) (A.slot j) := by
  apply Equiv.ext
  intro a
  by_cases ha : a ∈ Set.range A.slot
  · obtain ⟨t,rfl⟩ := ha
    have e : A.embed (swap i j) (A.slot t) = A.slot (swap i j t) :=
      Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) t
    rw [e]
    simp only [swap_apply_def, A.inj.eq_iff]
    split_ifs <;> rfl
  · have e : A.embed (swap i j) a = a :=
      Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective A.slot A.inj) ha
    rw [e, swap_apply_of_ne_of_ne (fun he => ha ⟨i,he.symm⟩) (fun he => ha ⟨j,he.symm⟩)]

theorem permute (μ : Shape n) (sep : Separated q) (p : GroupN h) :
    (representation n).rep μ (A.embed p) *ᵥ restrict μ (A.amplitude s u q) =
      s.character p • restrict μ (A.amplitude s u q) := by
  induction p using PermLift.induction with
  | one =>
    rw [map_one, (representation _).one, Matrix.one_mulVec]
    cases s <;> simp [Orientation.character]
  | step p i j hij ih =>
    have hsign : s.phase * s.character p = s.character (p * swap i j) := by
      cases s with
      | horizontal => exact one_mul _
      | vertical =>
        simp only [Orientation.character, Orientation.phase, Perm.sign_mul,
          Perm.sign_swap (show i ≠ j by omega), mul_neg_one]
        simp
    rw [map_mul, A.embed_swap, (representation _).mul, ← Matrix.mulVec_mulVec,
      representation_swap _ _ _ (A.adj i j hij), A.generator s u μ sep hij,
      Matrix.mulVec_smul, ih, smul_smul, hsign]

def prepared (q : Fin h → ℝ) {μ : Shape n} (x : Tableau μ → ℂ) (l : Label n) : ℂ :=
  if e : l.1 = μ then x (e ▸ l.2.1) * ((restrict μ (A.amplitude s u q) (e ▸ l.2.2) : ℝ) : ℂ)
  else 0

theorem prepared_right (sep : Separated q) {μ : Shape n} (x : Tableau μ → ℂ) (p : GroupN h) :
    Cut.right (A.embed p) (A.prepared s u q x) =
      (s.character p : ℂ) • A.prepared s u q x := by
  funext a
  obtain ⟨ν,P,Q⟩ := a
  by_cases e : ν = μ
  · subst ν
    have eq := congrArg (fun v => ((v Q : ℝ) : ℂ)) (A.permute s u μ sep p)
    simp only [Matrix.mulVec, dotProduct, Complex.ofReal_sum, Complex.ofReal_mul,
      Pi.smul_apply, smul_eq_mul] at eq
    simp only [Cut.right, prepared, ↓reduceDIte, Pi.smul_apply, smul_eq_mul]
    calc
      _ = x P * ∑ T : Tableau μ, ((representation n).rep μ (A.embed p) Q T : ℂ) *
          (restrict μ (A.amplitude s u q) T : ℂ) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun T _ => by ring
      _ = _ := by rw [eq]; ring
  · simp [Cut.right, prepared, e]

variable (B : Interval (n+k) h)

theorem is_tail (late : ∀ i, n ≤ (B.slot i).val) (p : GroupN h) :
    Cut.Tail n k (B.embed p) := by
  intro i
  have hn : i.castAdd k ∉ Set.range B.slot := by
    rintro ⟨j,hj⟩
    have hh := late j
    rw [hj, Fin.val_castAdd] at hh
    exact i.isLt.not_ge hh
  exact Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective B.slot B.inj) hn

/-- Every permutation of pending names in the strip acts by its
calculated sign on the reverse-sweep amplitudes. -/
theorem signed_suffix (v : Word.W (n+k)) (sep : Separated q) {μ : Shape (n+k)}
    (x : Tableau μ → ℂ) (late : ∀ i, n ≤ (B.slot i).val) (p : GroupN h)
    (a : Cut.Mask n k) (g : GroupN (n+k)) :
    Cut.reverse n k (Cut.left g (B.prepared s v q x)) (Cut.rename (B.embed p) (Cut.move g a)) =
      (s.character p : ℂ) • Cut.left (Cut.rank g a) (Cut.reverse n k (B.prepared s v q x) a) :=
  Cut.transported (B.is_tail late p) (B.prepared_right s v sep x p) g a

end Interval
end Fourier.Strip
