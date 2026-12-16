import Fourier.FrontierEnds
import Fourier.InputStrip
import Fourier.OutputStrip

/-!
# The ordered coordinate on each row of a signed rectangle

A row with H physical slots carries H successive insertion positions.
The first k positions encode the permutation of its k old letters.
The higher positions are the independent placements of its outstanding
hits in chronological order. At a crossing the current hit, if any,
extends the permutation by exactly one slot.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Strip Young.StripSeed StarShuffle Triangular Exterior
open SignedWindow SignedWindow.Data

variable {H h k : ℕ} {s : Orientation} {R S : YoungDiagram}

/-- Fisher–Yates coordinates, in the star-last gauge. -/
abbrev Draw (H : ℕ) := (j : Fin H) → Fin (j.val+1)

namespace Draw

def place (u : Draw H) (j : ℕ) : Fin (j+1) :=
  if hj : j < H then u ⟨j,hj⟩ else Fin.last j

def order (u : Draw H) : (k : ℕ) → Perm (Fin k)
  | 0 => 1
  | k+1 => shuffle (place u k) (order u k)

def weight (s : Orientation) (u : Draw H) (k : ℕ) : ℝ :=
  s.phase ^ (k - (place u k).val) / Real.sqrt ((k : ℝ)+1)

def rest (s : Orientation) (u : Draw H) (k : ℕ) : ℝ :=
  ∏ j ∈ Finset.Ico k H, weight s u j

theorem rest_step (s : Orientation) (u : Draw H) (hk : k < H) :
    rest s u k = weight s u k * rest s u (k+1) := by
  rw [rest, Finset.prod_eq_mul_prod_diff_singleton_of_mem (Finset.mem_Ico.mpr ⟨le_rfl,hk⟩)]
  unfold rest
  congr 2
  ext i
  simp
  omega

/-- Signed amplitude of a physical strip in the sorted content convention.
The value off a strip is irrelevant on geometric cuts. -/
def amplitude (s : Orientation) (A B : YoungDiagram) (u : Draw H) : ℝ :=
  if v : Valid s A B then
    let k := B.card - A.card
    let len : B.card = A.card + k := (Nat.add_sub_of_le (size_le v.le)).symm
    rest s u k * s.coeff (v.labels len) (order u k)
  else 0

theorem amplitude_eq (u : Draw H) (v : Valid s R S) (len : S.card = R.card+k) :
    amplitude s R S u = rest s u k * s.coeff (v.labels len) (order u k) := by
  unfold amplitude
  rw [dif_pos v]
  have hk : k = S.card - R.card := by omega
  subst k
  rfl

end Draw

private theorem twist_zero {I J : Type} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
    (f : I → ℂ) (g : J → ℂ) (M : Matrix I J ℂ) (i : I) (j : J) (z : M i j = 0) :
    (Matrix.diagonal f * M * Matrix.diagonal g) i j = 0 := by simp [z]

section Input

variable {α : Type} [LinearOrder α] [Fintype α] (d : Data α α)

omit [Fintype α] in
private theorem input_off (P P' : d.In h) (σ : Perm (Fin h))
    (bad : P ≠ P' ∨ ¬OldLegal (d.cols P) σ) :
    input (d.wordInput h) (reorder P.val σ) P' = 0 := by
  rw [input,Matrix.of_apply]
  apply Finset.sum_eq_zero
  intro τ _
  split
  next legal =>
    apply if_neg
    intro e
    have he := (reorder_eq_iff P.val P'.val σ τ).mp e
    have he' : P = P' := Subtype.ext he.1
    exact (bad.resolve_left (not_not.mpr he')) (by rw [he', he.2]; exact legal)
  next => rfl

omit [Fintype α] in
private theorem output_off (Q Q' : d.Out h) (τ : Perm (Fin h))
    (bad : Q ≠ Q' ∨ ¬Legal (d.rows Q ∘ τ)) :
    signed (d.wordAlphabet h) (reorder Q.val τ) Q' = 0 := by
  rw [signed,Matrix.of_apply]
  apply Finset.sum_eq_zero
  intro ρ _
  split
  next legal =>
    apply if_neg
    intro e
    have he := (reorder_eq_iff Q.val Q'.val τ ρ).mp e
    have he' : Q = Q' := Subtype.ext he.1
    exact (bad.resolve_left (not_not.mpr he')) (by rw [he', he.2]; exact legal)
  next => rfl

private theorem sym_input_off (v : d.Physical) (P P' : d.In h) (σ : Perm (Fin h))
    (bad : P ≠ P' ∨ ¬OldLegal (d.cols P) σ) :
    v.symmetricIn (d.wordInput h) (reorder P.val σ) P' = 0 := by
  exact @twist_zero _ _ _ _ (fun _ _ => Classical.propDecidable _) _ _ _ _ _ _ (input_off d P P' σ bad)

private theorem sym_output_off (v : d.Physical) (Q Q' : d.Out h) (τ : Perm (Fin h))
    (bad : Q ≠ Q' ∨ ¬Legal (d.rows Q ∘ τ)) :
    v.symmetricOut (d.wordAlphabet h) (reorder Q.val τ) Q' = 0 := by
  exact @twist_zero _ _ _ _ (fun _ _ => Classical.propDecidable _) _ _ _ _ _ _ (output_off d Q Q' τ bad)
end Input


def oldCoeff (sign : Orientation) (p : Fin h → Option ℝ) (σ : Perm (Fin h)) : ℝ :=
  match sign with
  | .vertical => source p σ
  | .horizontal => oldRoot p σ / Real.sqrt (h.factorial : ℝ)

theorem ordinary_coeff (t : Orientation) (w : Fin h → ℝ) (σ : Perm (Fin h)) :
    oldCoeff t (some ∘ w) σ = t.coeff w σ := by
  cases t with
  | vertical => exact no_star w σ
  | horizontal => simp [oldCoeff,Orientation.coeff,Strip.H,oldRoot,root,oldFactor,factor]

theorem shuffle_coeff (t : Orientation) (w : Fin k → ℝ) (u : Draw H) :
    oldCoeff t (withStar w) (Draw.order u (k+1)) =
      Draw.weight t u k * t.coeff w (Draw.order u k) := by
  rw [Draw.order]
  cases t with
  | vertical =>
    rw [oldCoeff,source_shuffle]
    simp only [Draw.weight, Orientation.phase,Orientation.coeff]
    ring
  | horizontal =>
    rw [oldCoeff, old_root, Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one,
      Real.sqrt_mul (by positivity)]
    simp only [Draw.weight, Orientation.phase, one_pow, Orientation.coeff,Strip.H]
    ring

section Labels
variable (c : Compatible (orient s R) (orient s S))

theorem prepare_at (P P' : (nodes c).table.normalized.In h) (σ : Perm (Fin h)) :
    (signedTile c h).prepare (reorder P.val σ) P' =
      if P = P' then (oldCoeff (dualSign s) ((nodes c).table.normalized.cols P) σ : ℂ)
      else 0 := by
  by_cases he : P = P'
  · subst P'
    rw [if_pos rfl]
    by_cases ok : OldLegal ((nodes c).table.normalized.cols P) σ
    · cases s with
      | horizontal =>
        exact (input_at ((nodes c).table.normalized.wordInput h) P P σ ok).trans (if_pos rfl)
      | vertical =>
        exact (Boundary.Nodes.vertical c).symmetricIn_at _ P σ ok
    · have hz := illegal_zero _ _ ok
      cases s with
      | horizontal =>
        change input ((nodes c).table.normalized.wordInput h) _ _ = (source _ _ : ℂ)
        refine (input_off _ P P σ (Or.inr ok)).trans ?_
        rw [hz,Complex.ofReal_zero]
      | vertical =>
        have hh : oldRoot ((nodes c).table.normalized.cols P) σ / Real.sqrt (h.factorial : ℝ) = 0 :=
          (mul_eq_zero.mp hz).resolve_left (by simp)
        change (Boundary.Nodes.vertical c).symmetricIn ((nodes c).table.normalized.wordInput h) _ _ =
          ((oldRoot _ _ / Real.sqrt (h.factorial : ℝ) : ℝ) : ℂ)
        refine (sym_input_off _ (Boundary.Nodes.vertical c) P P σ (Or.inr ok)).trans ?_
        rw [hh,Complex.ofReal_zero]
  · rw [if_neg he]
    cases s with
    | horizontal => exact input_off _ P P' σ (Or.inl he)
    | vertical => exact sym_input_off _ (Boundary.Nodes.vertical c) P P' σ (Or.inl he)

theorem expand_at (Q Q' : (nodes c).table.normalized.Out h) (τ : Perm (Fin h)) :
    (signedTile c h).expand (reorder Q.val τ) Q' =
      if Q = Q' then ((dualSign s).coeff ((nodes c).table.normalized.rows Q) τ : ℂ)
      else 0 := by
  by_cases he : Q = Q'
  · subst Q'
    rw [if_pos rfl]
    by_cases ok : Legal ((nodes c).table.normalized.rows Q ∘ τ)
    · cases s with
      | horizontal =>
        exact (signed_at ((nodes c).table.normalized.wordAlphabet h) Q Q τ ok).trans (if_pos rfl)
      | vertical => exact (Boundary.Nodes.vertical c).symmetricOut_at _ Q τ ok
    · have sep : Separated ((nodes c).table.normalized.rows Q) := by
        rw [← OutputStrip.labels c Q]
        exact Valid.separated _ _
      have hz := root_zero _ (sep.permute _ τ) ok
      cases s with
      | horizontal =>
        refine (output_off _ Q Q τ (Or.inr ok)).trans ?_
        simp [dualSign,Orientation.coeff,V,hz]
      | vertical =>
        refine (sym_output_off _ (Boundary.Nodes.vertical c) Q Q τ (Or.inr ok)).trans ?_
        simp [dualSign,Orientation.coeff,Strip.H,hz]
  · rw [if_neg he]
    cases s with
    | horizontal => exact output_off _ Q Q' τ (Or.inl he)
    | vertical => exact sym_output_off _ (Boundary.Nodes.vertical c) Q Q' τ (Or.inl he)


/-- The actual old strip together with all pending star placements.
At this cut only the placements after h remain external to the cell. -/
theorem input_factor (P : (nodes c).table.normalized.In h) (u : Draw H) (hh : h ≤ H) :
    Draw.amplitude (dualSign s) (signedIncoming c h P).val R u =
      Draw.rest (dualSign s) u h *
        oldCoeff (dualSign s) ((nodes c).table.normalized.cols P) (Draw.order u h) := by
  have v := InputStrip.valid c P
  rcases (signedIncoming c h P).property.2.2 with len | hit
  · rw [Draw.amplitude_eq u v len, InputStrip.ordinary c P len, ordinary_coeff]
  · have sub := size_le v.le
    change (signedIncoming c h P).val.card ≤ R.card at sub
    cases h with
    | zero => omega
    | succ k =>
      have len : R.card = (signedIncoming c (k+1) P).val.card + k := by omega
      rw [Draw.amplitude_eq u v len, InputStrip.starred c P len, shuffle_coeff,
        Draw.rest_step _ _ (show k < H from hh)]
      ring

theorem output_factor (Q : (nodes c).table.normalized.Out h) (u : Draw H) :
    Draw.amplitude (dualSign s) S (signedOutgoing c h Q).val u =
      Draw.rest (dualSign s) u h *
        (dualSign s).coeff ((nodes c).table.normalized.rows Q) (Draw.order u h) := by
  have v := OutputStrip.valid c Q
  refine (Draw.amplitude_eq u v (signedOutgoing c h Q).property.2.2).trans ?_
  rw [← OutputStrip.labels c Q]

end Labels
end Fourier.RectangleSchedule.Geometry
