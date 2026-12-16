import Fourier.StepChronology
import Fourier.WeakParticle

/-!
# Interlacing before the first blocked step

At step i only already emitted rows and strictly future inputs are
shifted. A neighboring gap of one could be inverted only if both ends
were shifted. The first failure of a local test occurs before any such
inversion, hence its zero matrix entry belongs to a weakly interlaced
table. Every step of an admissible word has this property.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Classical Matrix

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} {d : Data α β}
  (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k))

/-- A unit gap with both endpoints shifted would invert at this step. -/
def NoInversion (i : Fin k) : Prop :=
  ∀ a b, a < i → i < b → d.cols P (σ b) ≠ some (d.rows Q (τ a) + 1)

theorem noInversion_of_admissible
    (ok : Admissible (d.rows Q ∘ τ) (d.cols P) σ) (i : Fin k) :
    NoInversion Q τ P σ i :=
  fun a b ha hb => ok.2 a b (ha.trans hb)

/-- Local clearance up to, but not including, i suffices for this cut. -/
theorem noInversion_of_prefix (i : Fin k) (h : ∀ j, j < i → StepClear Q τ P σ j) :
    NoInversion Q τ P σ i := by
  intro a b ha hb he
  have hab := ha.trans hb
  have hn := ((stepClear_iff Q τ P σ a).mp (h a ha)).1 b hab.ne.symm
  simp [stepInput_at, hab, he] at hn

/-- An inadmissible pair already has a failed local test at a cut without
an inversion. Choosing the first failed test handles both violations. -/
theorem bad_step (bad : ¬ Admissible (d.rows Q ∘ τ) (d.cols P) σ) :
    ∃ i, NoInversion Q τ P σ i ∧ ¬ StepClear Q τ P σ i := by
  rw [admissible_iff_stepClear] at bad
  push Not at bad
  let s := Finset.univ.filter fun i => ¬ StepClear Q τ P σ i
  have hs : s.Nonempty := by
    obtain ⟨i, h⟩ := bad
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩⟩
  refine ⟨s.min' hs, noInversion_of_prefix Q τ P σ _ ?_,
    (Finset.mem_filter.mp (s.min'_mem hs)).2⟩
  intro j hj
  by_contra hn
  exact hj.not_ge (s.min'_le j (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hn⟩))

omit [LinearOrder β] in
private theorem original_input (i : Fin k) (a : α) (y : ℝ) (h : stepInput P σ i a = some y) :
    ∃ z, d.p a = some z ∧
      (y = z ∨ (y = z - 1 ∧ ∃ j, i < j ∧ reorder P.val σ j = a)) := by
  unfold stepInput at h
  split at h
  · rename_i hs
    cases e : d.p a with
    | none => simp [e] at h
    | some z =>
      rw [e, Option.map_some] at h
      exact ⟨z, rfl, .inr ⟨(Option.some.inj h).symm, hs⟩⟩
  · exact ⟨y, h, .inl rfl⟩

omit [LinearOrder β] in
private theorem original_lt (i : Fin k) (u : d.Interlaced)
    (a b : α) (y z : ℝ) (ha : stepInput P σ i a = some y) (hz : d.p a = some z)
    (hy : y ≤ z) (hb : stepInput P σ i b < some y) :
    d.q (u.upperRow b) < z := by
  cases he : stepInput P σ i b with
  | none =>
    have hn : d.p b = none := by
      unfold stepInput at he
      split at he <;> simpa using he
    rw [u.inputDistinct (hn.trans u.isStar.symm)]
    exact u.bottom a z hz
  | some x =>
    have hxy : x < y := by simpa [he] using hb
    obtain ⟨w, hw, hw'⟩ := original_input P σ i b x he
    have hlt : w < z + 1 := by rcases hw' with rfl | ⟨rfl, -⟩ <;> linarith
    have hle : w ≤ z := by
      obtain ⟨v, hv⟩ := u.input b w hw
      obtain ⟨r, hr⟩ := u.input a z hz
      rw [hv, hr] at hlt ⊢
      have e : v < r + 1 := by exact_mod_cast hlt
      exact_mod_cast show v ≤ r by omega
    have hne : w ≠ z := by
      intro e
      have eq := u.inputDistinct (hw.trans ((congrArg some e).trans hz.symm))
      rw [eq, ha] at hb
      simp at hb
    exact u.lower b a w z hw hz (lt_of_le_of_ne hle hne)

private theorem step_below (i : Fin k) (u : d.Interlaced) (safe : NoInversion Q τ P σ i)
    (a b : α) (y : ℝ) (ha : stepInput P σ i a = some y) (hb : stepInput P σ i b < some y) :
    stepOutput Q τ i (u.upperRow b) ≤ y := by
  obtain ⟨z, hz, hshift⟩ := original_input P σ i a y ha
  have hy : y ≤ z := by rcases hshift with rfl | ⟨rfl, -⟩ <;> linarith
  have hlt := original_lt P σ i u a b y z ha hz hy hb
  obtain ⟨v, hv⟩ := u.input a z hz
  have step (t : ℝ) (ht : ∃ m : ℤ, t = m) (h : t < z) : t + 1 ≤ z := by
    obtain ⟨m, hm⟩ := ht
    rw [hm, hv] at h ⊢
    have lt : m < v := by exact_mod_cast h
    exact_mod_cast show m + 1 ≤ v by omega
  have hgap := step _ ⟨_, u.output _⟩ hlt
  unfold stepOutput
  split
  · rename_i hrow
    rcases hshift with rfl | ⟨rfl, hcol⟩
    · exact hgap
    obtain ⟨j, hj, hj'⟩ := hrow
    obtain ⟨l, hl, hl'⟩ := hcol
    have hne : d.q (u.upperRow b) + 1 ≠ z := by
      intro eq
      apply safe j l hj hl
      change d.p (reorder P.val σ l) = some (d.q (reorder Q.val τ j) + 1)
      rw [hj', hl', hz, eq]
    have hint : ∃ m : ℤ, d.q (u.upperRow b) + 1 = m := by
      refine ⟨u.z (u.upperRow b) + 1, ?_⟩
      rw [u.output, Int.cast_add, Int.cast_one]
    exact le_sub_iff_add_le.mpr (step _ hint (lt_of_le_of_ne hgap hne))
  · rcases hshift with rfl | ⟨rfl, -⟩
    · exact hlt.le
    · exact le_sub_iff_add_le.mpr hgap

/-- Before any inversion the original pairing is still a weak
interlacing. In particular the table at the first failed test is valid. -/
def stepWeak (i : Fin k) (u : d.Interlaced) (l : Legal (d.rows Q ∘ τ))
    (m : OldLegal (d.cols P) σ) (safe : NoInversion Q τ P σ i) :
    (stepTable Q τ P σ i).Weak where
  injective := stepOutput_injective Q τ i u l
  inputDistinct := stepInput_injective P σ i u m
  star := u.star
  isStar := by simp [stepTable, stepInput, u.isStar]
  pair := u.upperRow
  upper := by
    intro a y ha
    obtain ⟨z, hz, hshift⟩ := original_input P σ i a y ha
    have hy : y ≤ z := by rcases hshift with rfl | ⟨rfl, -⟩ <;> linarith
    apply (hy.trans (u.upper a z hz)).trans
    change d.q (u.upperRow a) ≤ stepOutput Q τ i (u.upperRow a)
    unfold stepOutput
    split <;> linarith
  below := step_below Q τ P σ i u safe

variable [Fintype α] [Fintype β]

/-- Every selected step on an admissible legal output word is an
isometry on the entire one-particle alphabet, including the spectators. -/
theorem admissible_step_columns (i : Fin k) (u : d.Interlaced)
    (l : Legal (d.rows Q ∘ τ)) (ok : Admissible (d.rows Q ∘ τ) (d.cols P) σ) :
    (stepTable Q τ P σ i).normalized.particleᴴ * (stepTable Q τ P σ i).normalized.particle = 1 :=
  (stepWeak Q τ P σ i u l (ok.oldLegal _ _ _ (u.boundary.lower_forced Q τ P))
    (noInversion_of_admissible Q τ P σ ok i)).columns

/-- A rejected path has a zero entry in a genuinely isometric local table.
Later steps need not be interpreted to establish this zero. -/
theorem bad_step_unitary_zero (u : d.Interlaced)
    (l : Legal (d.rows Q ∘ τ)) (m : OldLegal (d.cols P) σ)
    (bad : ¬ Admissible (d.rows Q ∘ τ) (d.cols P) σ) :
    ∃ i, (stepTable Q τ P σ i).normalized.particleᴴ * (stepTable Q τ P σ i).normalized.particle = 1 ∧
      (stepTable Q τ P σ i).normalized.particle (reorder Q.val τ i) (reorder P.val σ i) = 0 := by
  obtain ⟨i, safe, fail⟩ := bad_step Q τ P σ bad
  exact ⟨i, (stepWeak Q τ P σ i u l m safe).columns,
    stepTable_zero Q τ P σ i u.boundary l m fail⟩

end Fourier.SignedWindow.Data
