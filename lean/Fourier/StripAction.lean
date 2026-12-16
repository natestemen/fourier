import Fourier.StripVector
import Fourier.PermLift

/-!
# Signed vectors on actual tableau intervals

Insert a strip word into consecutive positions of an ambient tableau.
The exterior entries are fixed. A single decreasing reference filling
suffices to realize every order of nonzero weight. This gives unit
vectors in the actual tableau space, not only in a formal word space.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Strip
open Equiv Contents Triangular Word

variable {n h : ℕ} {μ : Shape n} {q : Fin h → ℝ}

/-- The horizontal calculation is in transposed contents. -/
inductive Orientation | vertical | horizontal

namespace Orientation

def physical : Orientation → ℝ → ℝ
  | .vertical => id
  | .horizontal => Neg.neg

def coeff : Orientation → (Fin h → ℝ) → Perm (Fin h) → ℝ
  | .vertical => V
  | .horizontal => H

def phase : Orientation → ℝ
  | .vertical => -1
  | .horizontal => 1

theorem physical_inj (s : Orientation) : Function.Injective s.physical := by
  cases s <;> intro x y he <;> simpa [physical] using he

theorem mix_physical (s : Orientation) (x y : ℝ) :
    mix (s.physical x - s.physical y) = mix (x-y) := by
  cases s with
  | vertical => rfl
  | horizontal =>
    change mix (-x - -y) = _
    rw [show -x - -y = -(x-y) by ring, mix_neg]

theorem recurrence (s : Orientation) (sep : Separated q) (τ : Perm (Fin h))
    {i j : Fin h} (hij : i.val + 1 = j.val) :
    let d := s.physical (q (τ j)) - s.physical (q (τ i))
    d⁻¹ * s.coeff q τ + mix d * s.coeff q (τ * swap i j) = s.phase * s.coeff q τ := by
  cases s with
  | vertical => simpa [physical, coeff, phase] using Strip.vertical sep τ hij
  | horizontal =>
    simp only [physical, coeff, phase, one_mul]
    rw [show -q (τ j) - -q (τ i) = -(q (τ j) - q (τ i)) by ring]
    exact Strip.horizontal sep τ hij

theorem norm (s : Orientation) (sep : Separated q) :
    (∑ τ, s.coeff q τ ^ 2) = 1 := by
  cases s
  · exact sum_V_sq q sep
  · exact sum_H_sq sep

end Orientation

structure Interval (n h : ℕ) where
  slot : Fin h → Fin n
  inj : Function.Injective slot
  adj : ∀ i j : Fin h, i.val + 1 = j.val → (slot i).val + 1 = (slot j).val

namespace Interval

variable (A : Interval n h) (s : Orientation) (u : W n)

def word (q : Fin h → ℝ) (τ : Perm (Fin h)) : W n :=
  Function.extend A.slot (fun i => s.physical (q (τ i))) u

theorem inside (τ : Perm (Fin h)) (i : Fin h) :
    A.word s u q τ (A.slot i) = s.physical (q (τ i)) := A.inj.extend_apply _ _ i

theorem injective (sep : Separated q) : Function.Injective (A.word s u q) := by
  intro τ σ e
  apply Equiv.ext
  intro i
  have he := congrFun e (A.slot i)
  rw [inside, inside] at he
  exact sep.injective q (s.physical_inj he)

theorem swapped (τ : Perm (Fin h)) (i j : Fin h) :
    A.word s u q (τ * swap i j) = flip (A.slot i) (A.slot j) (A.word s u q τ) := by
  funext a
  by_cases ha : a ∈ Set.range A.slot
  · obtain ⟨a,rfl⟩ := ha
    have hs : swap (A.slot i) (A.slot j) (A.slot a) = A.slot (swap i j a) := by
      simp only [swap_apply_def, A.inj.eq_iff]
      split_ifs <;> rfl
    rw [inside, Word.flip, hs, inside]
    rfl
  · rw [Word.flip, swap_apply_of_ne_of_ne (fun e => ha ⟨i,e.symm⟩) (fun e => ha ⟨j,e.symm⟩)]
    exact (Function.extend_apply' _ _ _ ha).trans (Function.extend_apply' _ _ _ ha).symm

def amplitude (q : Fin h → ℝ) (w : W n) : ℝ :=
  ∑ τ, if w = A.word s u q τ then s.coeff q τ else 0

theorem on_word (sep : Separated q) (τ : Perm (Fin h)) :
    A.amplitude s u q (A.word s u q τ) = s.coeff q τ := by
  simp [amplitude, (A.injective s u sep).eq_iff]

private theorem outside {w : W n} (hw : w ∉ Set.range (A.word s u q)) :
    A.amplitude s u q w = 0 := by
  apply Finset.sum_eq_zero
  intro τ _
  exact if_neg fun e => hw ⟨τ,e.symm⟩

theorem eigen_step (sep : Separated q) {i j : Fin h} (hij : i.val + 1 = j.val) (w : W n) :
    step (A.slot i) (A.slot j) (A.amplitude s u q) w = s.phase * A.amplitude s u q w := by
  by_cases hw : w ∈ Set.range (A.word s u q)
  · obtain ⟨τ,rfl⟩ := hw
    rw [step, gap, inside, inside, ← swapped, on_word _ _ _ sep, on_word _ _ _ sep]
    exact s.recurrence sep τ hij
  · have hf : flip (A.slot i) (A.slot j) w ∉ Set.range (A.word s u q) := by
      rintro ⟨τ,he⟩
      exact hw ⟨τ * swap i j, by rw [swapped, he, flip_twice]⟩
    rw [step, outside _ _ _ hw, outside _ _ _ hf, mul_zero, mul_zero, add_zero, mul_zero]

/-- The restriction to actual standard tableaux is a Young eigenvector. -/
theorem generator (μ : Shape n) (sep : Separated q) {i j : Fin h}
    (hij : i.val + 1 = j.val) :
    Young.generator μ (A.slot i) (A.slot j) *ᵥ Young.restrict μ (A.amplitude s u q) =
      s.phase • Young.restrict μ (A.amplitude s u q) := by
  rw [Young.action μ (A.adj i j hij)]
  funext T
  exact A.eigen_step s u sep hij (eigen μ T)

/-- A decreasing reference order and a single filling certify that no
nonzero formal coefficient is lost on restriction to tableaux. -/
theorem realize (sep : Separated q) (seed : Perm (Fin h)) (sorted : StrictAnti (q ∘ seed))
    (T : Tableau μ) (start : eigen μ T = A.word s u q seed)
    (τ : Perm (Fin h)) (nz : root (q ∘ τ) ≠ 0) :
    ∃ U : Tableau μ, eigen μ U = A.word s u q τ := by
  obtain ⟨p,rfl⟩ := (Equiv.mulLeft seed).surjective τ
  change root (q ∘ ⇑(seed * p)) ≠ 0 at nz
  change ∃ U : Tableau μ, eigen μ U = A.word s u q (seed * p)
  induction p using PermLift.induction_ascent with
  | one => rw [mul_one]; exact ⟨T,start⟩
  | step p i j hij asc ih =>
    let r := seed * p
    rw [← mul_assoc] at nz ⊢
    have pos : 0 < q (r i) - q (r j) := sub_pos.mpr (sorted asc)
    have eq := mix_root (Separated.permute q sep (r * swap i j)) hij
    have comp : q ∘ ⇑(r * swap i j) ∘ ⇑(swap i j) = q ∘ r := by
      funext a
      simp
    simp only [Function.comp_assoc, comp] at eq
    change mix (q ((r * swap i j) j) - q ((r * swap i j) i)) * root (q ∘ r) =
      (1 + (q ((r * swap i j) j) - q ((r * swap i j) i))⁻¹) *
      root (q ∘ ⇑(r * swap i j)) at eq
    simp only [Perm.mul_apply, swap_apply_right, swap_apply_left] at eq
    have nz' := mul_ne_zero (show 1 + (q (r i) - q (r j))⁻¹ ≠ 0 by positivity) nz
    rw [← eq] at nz'
    obtain ⟨S,hS⟩ := ih (right_ne_zero_of_mul nz')
    have hc : ¬ S.box (A.slot i) < S.box (A.slot j) := by
      intro cmp
      have e := Young.blocked (A.adj i j hij) S cmp
      rw [gap, hS, inside, inside, Orientation.mix_physical,
        show q ((seed*p) j) - q ((seed*p) i) = -(q (r i) - q (r j)) by dsimp [r]; ring,
        mix_neg] at e
      exact left_ne_zero_of_mul nz' e
    exact ⟨S.exchange _ _ (A.adj i j hij) hc, by
      rw [Young.exchange_word S (A.adj i j hij) hc, hS, swapped]⟩

theorem norm_sq (sep : Separated q) (seed : Perm (Fin h)) (sorted : StrictAnti (q ∘ seed))
    (T : Tableau μ) (start : eigen μ T = A.word s u q seed) :
    (∑ S : Tableau μ, (Young.restrict μ (A.amplitude s u q) S)^2) = 1 := by
  have split (w : W n) : (A.amplitude s u q w)^2 =
      ∑ τ, if w = A.word s u q τ then (s.coeff q τ)^2 else 0 := by
    by_cases hw : w ∈ Set.range (A.word s u q)
    · obtain ⟨τ,rfl⟩ := hw
      simp [on_word _ _ _ sep, (A.injective s u sep).eq_iff]
    · have h (τ) : w ≠ A.word s u q τ := fun e => hw ⟨τ,e.symm⟩
      simp [outside _ _ _ hw, h]
  simp only [Young.restrict, Function.comp_apply, split]
  rw [Finset.sum_comm, ← s.norm sep]
  apply Finset.sum_congr rfl
  intro τ _
  by_cases nz : root (q ∘ τ) = 0
  · have zero : s.coeff q τ = 0 := by cases s <;> simp [Orientation.coeff, V, H, nz]
    simp [zero]
  obtain ⟨U,hu⟩ := A.realize s u sep seed sorted T start τ nz
  simp [← hu, (Young.eigen_injective μ).eq_iff]

end Interval
end Fourier.Strip
