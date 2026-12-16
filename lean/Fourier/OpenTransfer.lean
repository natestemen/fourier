import Fourier.OpenCell

/-!
# Unrestricted signed transfer

For any fixed earlier tableau, apply all placements of the old strip
and contract the actual group columns. The answer is the physical tile
entry times the output suffix and the incoming group column. There is
no assumption that either pair of intermediate shapes is admissible.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.OpenCell
open Contents Strip Young Young.SignedInduction Young.StripSeed
open InputStrip (Placement lower)
open OutputStrip (base target)

variable {s : Orientation} {m n M k h : ℕ}

section Labels
variable {R S : YoungDiagram} (c : Compatible (orient s R) (orient s S))
  (P : (nodes c).table.normalized.In h) (Q : (nodes c).table.normalized.Out h)
  (start : (lower c P).card ≤ S.card) (len : R.card = (lower c P).card + k)
  (V : Tableau (base (lower c P))) (T : Tableau (base S)) (g : GroupN S.card)
  (Y : Tableau (target c Q)) (pre : Extends T Y)

include pre in
theorem collect_labels :
    (amplitude (K := base (lower c P)) (R := base R) start len
        (InputStrip.valid c P) V g Y : ℂ) =
      (suffix (dualSign s) T Y : ℂ) * coefficient s h (lower c P) R S (target c Q).val *
        (entry s V T g : ℂ) := by
  rw [amplitude,Placement.collect_apply,coefficient_labels,
    suffix_valid (S := base S) (B := target c Q) (OutputStrip.valid c Q)]
  exact PhysicalStream.cell c P len V Q T g Y pre

end Labels

private theorem collect_diagrams {K R S : YoungDiagram} {B : Shape (S.card+h)}
    (c : Compatible (orient s R) (orient s S))
    (ok : admissible s h K R S B.val)
    (start : K.card ≤ S.card) (len : R.card = K.card+k)
    (v : Valid (dualSign s) K R) (V : Tableau (base K)) (T : Tableau (base S))
    (g : GroupN S.card) (Y : Tableau B) (pre : Extends T Y) :
    (amplitude (K := base K) (R := base R) start len v V g Y : ℂ) =
      (suffix (dualSign s) T Y : ℂ) * coefficient s h K R S B.val * (entry s V T g : ℂ) := by
  obtain ⟨P,hP⟩ := (signedIncoming c h).surjective ⟨K,ok.1⟩
  obtain ⟨Q,hQ⟩ := (signedOutgoing c h).surjective ⟨B.val,ok.2⟩
  have eqK : lower c P = K := congrArg Subtype.val hP
  have eqD : (signedOutgoing c h Q).val = B.val := congrArg Subtype.val hQ
  have eqB : target c Q = B := Subtype.ext eqD
  subst K B
  exact collect_labels c P Q start len V T g Y pre

variable {K : Shape m} {R : Shape M} {S : Shape n} {B : Shape (n+h)}
  (start : m ≤ n) (len : M = m+k) (v : Valid (dualSign s) K.val R.val)
  (V : Tableau K) (T : Tableau S) (g : GroupN n) (Y : Tableau B) (pre : Extends T Y)

include pre in
theorem collect_cell :
    (Placement.collect start len g s (dualSign s) B
      (vector (κ := K) (ν := R) v len V) Y : ℂ) =
      (suffix (dualSign s) T Y : ℂ) * coefficient s h K.val R.val S.val B.val *
        (entry s V T g : ℂ) := by
  by_cases ok : admissible s h K.val R.val S.val B.val
  · have c := signed_valley (s := s) (h := h) (R := R.val) (S := S.val) ⟨K.val,ok.1⟩
    rcases K with ⟨K,hK⟩
    rcases R with ⟨R,hR⟩
    rcases S with ⟨S,hS⟩
    subst m M n
    exact collect_diagrams c ok start len v V T g Y pre
  · rw [off_domain ok,mul_zero,zero_mul]
    exact (congrArg Complex.ofReal (invalid start len v V T g Y pre ok)).trans Complex.ofReal_zero

include pre in
theorem sum_cell :
    (∑ p : Placement k h, ∑ W : Tableau R,
      (entry s W Y (Placement.run start len g p) : ℂ) *
        ((p.weight (dualSign s) * vector v len V W : ℝ) : ℂ)) =
      (suffix (dualSign s) T Y : ℂ) * coefficient s h K.val R.val S.val B.val *
        (entry s V T g : ℂ) := by
  rw [← collect_cell start len v V T g Y pre]
  exact (Placement.collect_apply start len g s (dualSign s) B _ Y).symm

/-- Read the earlier tableau directly from the unrestricted output. -/
theorem full_cell :
    let U := take Y (Nat.le_add_right n h)
    (Placement.collect start len g s (dualSign s) B
      (vector (κ := K) (ν := R) v len V) Y : ℂ) =
      (suffix (dualSign s) U.2 Y : ℂ) * coefficient s h K.val R.val U.1.val B.val *
        (entry s V U.2 g : ℂ) :=
  collect_cell start len v V _ g Y (take_extends Y (Nat.le_add_right n h))

/-- Contracting the emitted strip recovers the tile times the incoming
column. A forbidden output sector also gives the correct zero scalar. -/
theorem project_cell :
    (∑ Y : Tableau B, (suffix (dualSign s) T Y : ℂ) *
      (Placement.collect start len g s (dualSign s) B
        (vector (κ := K) (ν := R) v len V) Y : ℂ)) =
      coefficient s h K.val R.val S.val B.val * (entry s V T g : ℂ) := by
  by_cases w : Valid (dualSign s) S.val B.val
  · calc
      _ = ∑ Y : Tableau B, ((vector w rfl T Y ^ 2 : ℝ) : ℂ) *
          (coefficient s h K.val R.val S.val B.val * (entry s V T g : ℂ)) := by
        refine Finset.sum_congr rfl fun Y _ => ?_
        rw [suffix_valid w]
        by_cases nz : vector w rfl T Y = 0
        · simp [nz]
        rw [collect_cell start len v V T g Y (vector_prefix w rfl T Y nz),
          suffix_valid w,Complex.ofReal_pow,sq]
        ring
      _ = _ := by
        rw [← Finset.sum_mul,← Complex.ofReal_sum,vector_norm,Complex.ofReal_one,one_mul]
  · have bad : ¬ admissible s h K.val R.val S.val B.val := fun ok => w ok.2.2.1
    simp [off_domain bad,suffix,w]

end Fourier.DiagramWindow.OpenCell
