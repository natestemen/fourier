import Fourier.StepResidues
import Fourier.StepPrefix
import Fourier.PhaseSweep

/-!
# A unitary ordered stream on the full word registers

An elementary step sees only strictly earlier output letters and
strictly later input letters. It uses all the shifted coordinates,
including the spectators. Use the original table as a unitary extension
on malformed controls. For a forbidden order a zero factor occurs
before this extension can affect its amplitude.

Theorems below derive the ordered entries and global isometry. Neither
the chronological filter nor a promise on a final subset is an operation
in the definition of the sweep.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular CausalSweep
open scoped Classical Matrix

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} (d : Data α β)

/-- The same formula is used for arbitrary input and output words,
including repeated letters. -/
def moving (q : Fin k → β) (p : Fin k → α) (i : Fin k) : Data α β where
  q b := if ∃ j, j < i ∧ q j = b then d.q b + 1 else d.q b
  p a := if ∃ j, i < j ∧ p j = a then (d.p a).map (· - 1) else d.p a
  row _ := 1
  col _ := 1

theorem moving_eq (q q' : Fin k → β) (p p' : Fin k → α) (i : Fin k)
    (hq : ∀ j, j < i → q j = q' j) (hp : ∀ j, i < j → p j = p' j) :
    d.moving q p i = d.moving q' p' i := by
  have he (b : β) : (∃ j, j < i ∧ q j = b) ↔ (∃ j, j < i ∧ q' j = b) := by
    exact exists_congr fun j => and_congr_right fun h => by rw [hq j h]
  have hf (a : α) : (∃ j, i < j ∧ p j = a) ↔ (∃ j, i < j ∧ p' j = a) := by
    exact exists_congr fun j => and_congr_right fun h => by rw [hp j h]
  simp only [moving, he, hf]

variable [Fintype α] [Fintype β]

/-- A unitary extension on every control. The test depends only on
the moving list, outside the current one-particle register. -/
def gates (k : ℕ) : Controls α β k :=
  fun q p i =>
    let t := d.moving q p i
    if Nonempty t.Weak then t.normalized.particle else d.normalized.particle

theorem gates_causal (k : ℕ) : Causal (d.gates k) := by
  intro q q' p p' i hq hp
  simp only [gates, moving_eq d q q' p p' i hq hp]

def stream (k : ℕ) := network (d.gates k)

variable {d} (u : d.Interlaced)

include u in
theorem gate_columns (q : Fin k → β) (p : Fin k → α) (i : Fin k) :
    (d.gates k q p i)ᴴ * d.gates k q p i = 1 := by
  simp only [gates]
  split
  · rename_i hw
    exact hw.some.columns
  · exact u.one_particle.1

include u in
theorem stream_columns (k : ℕ) : (d.stream k)ᴴ * d.stream k = 1 :=
  CausalSweep.columns u.star (u.upperRow u.star) _ (d.gates_causal k) (gate_columns u)

include u in
theorem stream_rows (k : ℕ) : d.stream k * (d.stream k)ᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq _ _ ℂ
    (Fintype.card_congr (Equiv.arrowCongr (Equiv.refl (Fin k)) u.upperRow.symm))).mpr
    (stream_columns u k)

variable (Q : d.normalized.Out k) (τ : Perm (Fin k)) (P : d.normalized.In k) (σ : Perm (Fin k))

theorem gate_at (i : Fin k) (hw : (stepTable Q τ P σ i).Weak) :
    d.gates k (reorder Q.val τ) (reorder P.val σ) i =
      (stepTable Q τ P σ i).normalized.particle := by
  have h : d.moving (reorder Q.val τ) (reorder P.val σ) i = stepTable Q τ P σ i := rfl
  simp only [gates, h, if_pos (show Nonempty (stepTable Q τ P σ i).Weak from ⟨hw⟩)]

/-- This is the ordered-word premise of the two signed compression
theorems. The ambient matrix was defined without a path product test. -/
theorem stream_entry (l : Legal (d.normalized.rows Q ∘ τ))
    (m : OldLegal (d.normalized.cols P) σ) :
    d.stream k (reorder Q.val τ) (reorder P.val σ) =
      physicalEntry (u.spectators k) Q τ P σ := by
  rw [stream, network, Matrix.of_apply, physicalEntry]
  split
  next ok =>
    rw [Complex.ofReal_prod]
    refine Finset.prod_congr rfl fun i _ => ?_
    have safe := noInversion_of_admissible Q τ P σ ok i
    rw [gate_at Q τ P σ i (stepWeak Q τ P σ i u.normalizedBoundary l m safe)]
    exact step_entry Q τ P σ i ((admissible_iff_stepClear Q τ P σ).mp ok i)
  next bad =>
    obtain ⟨i,safe,fail⟩ := bad_step Q τ P σ bad
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    rw [gate_at Q τ P σ i (stepWeak Q τ P σ i u.normalizedBoundary l m safe)]
    exact stepTable_zero Q τ P σ i u.normalizedBoundary.boundary l m fail

private theorem same_one {I : Type} (e f : DecidableEq I) :
    @One.one _ (@Matrix.one I ℂ e _ _) = @One.one _ (@Matrix.one I ℂ f _ _) := by rw [Subsingleton.elim e f]

include u in
/-- Every legal signed input is transported exactly. The equality covers
all output words and proves zero leakage outside the signed subspace. -/
theorem horizontal_stream (k : ℕ) :
    d.stream k * input (d.normalized.wordInput k) =
      signed (d.normalized.wordAlphabet k) * d.normalized.block k := by
  apply u.horizontal
  · exact (stream_columns u k).trans (same_one _ _)
  intro Q τ l P σ m
  exact stream_entry u Q τ P σ l m

include u in
/-- Reversing the physical sweep on a signed output implements precisely
the inverse exterior transform, including the original star placements. -/
theorem horizontal_inverse (k : ℕ) :
    (d.stream k)ᴴ * signed (d.normalized.wordAlphabet k) =
      input (d.normalized.wordInput k) * (d.normalized.block k)ᴴ := by
  have h := congrArg (fun A => (d.stream k)ᴴ * A * (d.normalized.block k)ᴴ)
    (horizontal_stream u k)
  simp only [← Matrix.mul_assoc, stream_columns u, Matrix.one_mul] at h
  simpa only [Matrix.mul_assoc, (u.unitary k).2, Matrix.mul_one] using h.symm

namespace Physical
variable (v : d.normalized.Physical)

def verticalSweep (k : ℕ) := network (v.decorate (d.gates k))

include u in
theorem vertical_columns (k : ℕ) :
    (verticalSweep v k)ᴴ * verticalSweep v k = 1 :=
  v.decorated_network_columns _ u.star (u.upperRow u.star) (d.gates_causal k) (gate_columns u)

include u in
theorem vertical_output (k : ℕ) :
    verticalSweep v k * v.symmetricIn (d.normalized.wordInput k) =
      v.symmetricOut (d.normalized.wordAlphabet k) * v.verticalBlock k := by
  apply u.vertical _ _ v
  · exact (vertical_columns u v k).trans (same_one _ _)
  intro Q τ l P σ m
  change network (v.decorate (d.gates k)) (reorder Q.val τ) (reorder P.val σ) = _
  rw [v.network_decorate]
  exact congrArg (_ * ·) (stream_entry u Q τ P σ l m)

end Physical
end Fourier.SignedWindow.Data
