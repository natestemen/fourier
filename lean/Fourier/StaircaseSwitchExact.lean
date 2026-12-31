import Fourier.StaircaseSwitchTape

/-!
# Action on the original box records

The two orderings share one positive integer d. Sorting sends them to
the same pair of records with opposite order bits. Conjugating the
reflection gives the signed axial reciprocal and the positive mixing
coefficient on the two original encodings.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Pair
open CliffordT Rotation Synthesis Wires

variable {n w : ℕ} (a : Pair n w) (K : Routine) (t : ℕ) {x y : Bits n}

def diag (e : Bool) (d : ℤ) : ℂ := if e then (((d : ℝ)⁻¹ : ℝ) : ℂ) else 1
def off (e : Bool) (d : ℤ) : ℂ := if e then (Fourier.Word.mix d : ℂ) else 0

include K in
private theorem reflection_column (x : Bits n) (b : Bool) {d : ℕ}
    (gap : a.delta x = d) (pos : 0 < d) :
    a.reflection t (ket (tape w t) x b) =
      leading (x a.enable) b d • ket (tape w t) x b +
      crossing (x a.enable) d • ket (tape w t) x (!b) := by
  unfold delta at gap
  have den := a.ports.denominator_correct x (by omega)
  rw [show a.ports.cross x - a.ports.other x = d by omega] at den
  have h := column K a.enable a.ports.square.program
    (numerator (w := w)) a.ports.denominator t x pos (a.ports.numerator_correct x) den b
  exact h

private theorem unsort {q : ℕ} (U V : Unitary q) (v z : State q) (r s : ℂ)
    (h : V (U v) = r • U v + s • U z) :
    ((U.trans V).trans U.symm) v = r • v + s • z := by
  apply U.injective
  change U (U.symm (V (U v))) = _
  rw [U.apply_symm_apply,h,map_add,map_smul,map_smul]

include K in
theorem basis (h : a.Exchanged x y) (ne : a.delta x ≠ 0) :
    a.exactGate t (ket (tape w t) x false) =
      diag (x a.enable) (a.delta x) • ket (tape w t) x false +
      off (x a.enable) (a.delta x) • ket (tape w t) y false := by
  apply unsort (eval (a.order _ (fits w t))) (a.reflection t)
  rw [a.open_pair _ h,a.open_pair _ h.symm]
  obtain ⟨neg,ctrl⟩ := a.swapped h
  rcases lt_or_gt_of_ne ne with lt | gt
  · have pos : 0 < a.delta y := by omega
    have e : a.delta x = -((a.delta y).toNat : ℤ) := by omega
    rw [if_pos lt,if_neg pos.not_gt,decide_eq_true lt,decide_eq_false pos.not_gt,
      a.reflection_column K t y true (d := (a.delta y).toNat) (by omega) (by omega)]
    simp only [leading,crossing,diag,off,ctrl,e,Int.cast_neg,Int.cast_natCast,
      Fourier.Word.mix_neg,inv_neg,Bool.not_true,if_true]
  · have lt : a.delta y < 0 := by omega
    rw [if_neg gt.not_gt,if_pos lt,decide_eq_false gt.not_gt,decide_eq_true lt,
      a.reflection_column K t x false (d := (a.delta x).toNat) (by omega) (by omega)]
    have cast : ((a.delta x).toNat : ℝ) = (a.delta x : ℝ) := by
      rw [← Int.cast_natCast,Int.toNat_of_nonneg gt.le]
    simp [cast,leading,crossing,diag,off]

end Fourier.Staircase.Switch.Pair
