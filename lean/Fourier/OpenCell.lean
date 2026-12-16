import Fourier.OutputSupport

/-!
# A signed cell on arbitrary diagrams

The scalar for four physical diagrams is the compressed entry obtained
by inverting the boundary label bijections. It is zero off their
geometric domain. The following results apply to all final tableaux,
with the initial tableau of the emitted word held fixed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.OpenCell
open Contents Strip Young Young.SignedInduction Young.StripSeed
open InputStrip (Placement)
open OutputStrip (base target)

variable {s : Orientation} {m n M k h : ℕ}

def admissible (s : Orientation) (h : ℕ) (K R S B : YoungDiagram) : Prop :=
  (Valid (dualSign s) K R ∧ Valid s K S ∧ (R.card = K.card + h ∨ R.card+1 = K.card + h)) ∧
  (Valid s R B ∧ Valid (dualSign s) S B ∧ B.card = S.card + h)

/-- Evaluate the physical block at its unique incoming and outgoing
labels. The compatible sector is determined by either diagram. -/
def block {R S : YoungDiagram} (a : SignedValley s R S h) (b : SignedPeak s R S h) : ℂ :=
  let c := signed_valley a
  (signedTile c h).compressed ((signedOutgoing c h).symm b) ((signedIncoming c h).symm a)

def coefficient (s : Orientation) (h : ℕ) (K R S B : YoungDiagram) : ℂ :=
  if ok : admissible s h K R S B then
    block (s := s) (R := R) (S := S) (h := h) ⟨K,ok.1⟩ ⟨B,ok.2⟩
  else 0

theorem coefficient_valley {R S : YoungDiagram} (a : SignedValley s R S h)
    (b : SignedPeak s R S h) :
    coefficient s h a.val R S b.val = block a b := by
  rw [coefficient,dif_pos (show admissible s h a.val R S b.val from ⟨a.property,b.property⟩)]

theorem coefficient_labels {R S : YoungDiagram} (c : Compatible (orient s R) (orient s S))
    (Q : (nodes c).table.normalized.Out h) (P : (nodes c).table.normalized.In h) :
    coefficient s h (InputStrip.lower c P) R S (target c Q).val =
      (signedTile c h).compressed Q P := by
  refine (coefficient_valley (signedIncoming c h P) (signedOutgoing c h Q)).trans ?_
  change (signedTile c h).compressed ((signedOutgoing c h).symm (signedOutgoing c h Q))
    ((signedIncoming c h).symm (signedIncoming c h P)) = _
  rw [Equiv.symm_apply_apply,Equiv.symm_apply_apply]

theorem off_domain {K R S B : YoungDiagram} (e : ¬ admissible s h K R S B) :
    coefficient s h K R S B = 0 := by rw [coefficient,dif_neg e]

variable {K : Shape m} {R : Shape M} {S : Shape n} {B : Shape (n+h)}

def suffix (d : Orientation) (T : Tableau S) (Y : Tableau B) : ℝ :=
  if w : Valid d S.val B.val then vector w rfl T Y else 0

theorem suffix_valid (w : Valid s S.val B.val) (T : Tableau S) (Y : Tableau B) :
    suffix s T Y = vector w rfl T Y := by rw [suffix,dif_pos w]

variable (start : m ≤ n) (len : M = m+k) (v : Valid (dualSign s) K.val R.val)
  (V : Tableau K) (T : Tableau S) (g : GroupN n) (Y : Tableau B) (pre : Extends T Y)

abbrev amplitude : ℝ :=
  Placement.collect start len g s (dualSign s) B (vector (κ := K) (ν := R) v len V) Y

include pre in
theorem invalid_incoming (bad : ¬ Valid s K.val S.val) :
    amplitude start len v V g Y = 0 := by
  apply Complex.ofReal_injective
  rw [amplitude,Placement.collect_apply,Complex.ofReal_zero]
  apply Finset.sum_eq_zero
  intro p _
  apply Finset.sum_eq_zero
  intro W _
  by_cases nz : vector (κ := K) (ν := R) v len V W = 0
  · simp [nz]
  have extW : Extends V W := vector_prefix (κ := K) (ν := R) v len V W nz
  have he := (Placement.flow start len p).global s W Y g
    (show (Placement.flow start len p).r 0 = m by
      simp only [Placement.flow,Placement.count_zero,Nat.add_zero]) V T extW pre
  have zero : entry s V T g = 0 := by rw [entry,dif_neg bad]
  rw [Placement.run,he,zero,mul_zero,Complex.ofReal_zero,zero_mul]

theorem invalid_final (bad : ¬ Valid s R.val B.val) :
    amplitude start len v V g Y = 0 := by
  apply Complex.ofReal_injective
  rw [amplitude,Placement.collect_apply,Complex.ofReal_zero]
  simp [entry,bad]

include pre in
theorem invalid_suffix (bad : ¬ Valid (dualSign s) S.val B.val) :
    amplitude start len v V g Y = 0 :=
  Placement.collect_zero start len g s (dualSign s) B _
    (vector_signed (κ := K) (ν := R) v len V) T Y pre bad

theorem invalid_size (bad : ¬ (h = k ∨ h = k+1)) :
    amplitude start len v V g Y = 0 := by
  unfold amplitude Placement.collect
  have empty : IsEmpty (Placement k h) := ⟨by
    intro p
    apply bad
    cases p <;> omega⟩
  simp

include pre in
theorem invalid (bad : ¬ admissible s h K.val R.val S.val B.val) :
    amplitude start len v V g Y = 0 := by
  by_cases i : Valid s K.val S.val
  · by_cases j : Valid s R.val B.val
    · by_cases b : Valid (dualSign s) S.val B.val
      · apply invalid_size
        intro size
        exact bad ⟨⟨v,i,by rw [K.property,R.property]; omega⟩,
          ⟨j,b,by rw [S.property,B.property]⟩⟩
      · exact invalid_suffix start len v V T g Y pre b
    · exact invalid_final start len v V g Y j
  · exact invalid_incoming start len v V T g Y pre i

end Fourier.DiagramWindow.OpenCell
