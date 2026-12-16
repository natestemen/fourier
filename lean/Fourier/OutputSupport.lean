import Fourier.OutputCharacter
import Fourier.PhysicalCell

/-!
# Output support of the physical transfer

For any final shape, the sum of actual group columns is supported only
on tableaux with the required signed suffix. We may fix any earlier
tableau while checking this condition because the generators on the
suffix preserve the entire prefix.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv

variable {m n h : ℕ} {κ : Shape m} {ν : Shape n} {s : Orientation}
  (T : Tableau κ) (F : Tableau ν → ℝ)

def restrictPrefix : Tableau ν → ℝ := fun U => if Extends T U then F U else 0

theorem fixed_restrictPrefix : FixedPrefix T (restrictPrefix T F) := by
  intro U nz
  by_cases pre : Extends T U
  · exact pre
  · simp [restrictPrefix,pre] at nz

theorem signed_restrictPrefix (sig : SignedSuffix s m F) :
    SignedSuffix s m (restrictPrefix T F) := by
  intro i j adj lo
  funext U
  have eq (V : Tableau ν) (nz : generator ν i j U V ≠ 0) :
      Extends T U ↔ Extends T V := by
    by_cases e : U = V
    · rw [e]
    have same (a : Fin n) (b : Fin m) (he : a.val = b.val) :
        U.box a = V.box a := by
      rw [generator_support adj U V e nz a,swap_apply_of_ne_of_ne (by omega) (by omega)]
    exact ⟨fun f a b he => (same a b he).symm.trans (f a b he),
      fun f a b he => (same a b he).trans (f a b he)⟩
  have act : (generator ν i j *ᵥ restrictPrefix T F) U =
      if Extends T U then (generator ν i j *ᵥ F) U else 0 := by
    rw [Matrix.mulVec,dotProduct,Matrix.mulVec,dotProduct,Finset.ite_sum_zero]
    refine Finset.sum_congr rfl fun V _ => ?_
    by_cases nz : generator ν i j U V = 0
    · simp [nz]
    · rw [restrictPrefix,← eq V nz,mul_ite,mul_zero]
  rw [act,sig i j adj lo]
  simp [restrictPrefix,mul_ite]

theorem SignedSuffix.support (sig : SignedSuffix s m F) (len : n = m+h)
    (U : Tableau ν) (pre : Extends T U) (nz : F U ≠ 0) : Valid s κ.val ν.val := by
  apply valid_of_nonzero len (fixed_restrictPrefix T F) (signed_restrictPrefix T F sig)
  intro ez
  have he := congrFun ez U
  simp [restrictPrefix,pre,nz] at he

end Fourier.Young.StripSeed

namespace Fourier.DiagramWindow.InputStrip.Placement
open Contents Strip Young Young.StripSeed Young.SignedInduction

variable {m n k h M : ℕ} (start : m ≤ n) (len : M = m+k) (g : GroupN n)
  (s d : Orientation) {A : Shape M} (B : Shape (n+h)) (X : Tableau A → ℝ)

theorem collect_apply (Y : Tableau B) :
    (collect start len g s d B X Y : ℂ) =
      ∑ p : Placement k h, ∑ W : Tableau A,
        (entry s W Y (run start len g p) : ℂ) * ((p.weight d * X W : ℝ) : ℂ) := by
  simp only [collect,Finset.sum_apply,term,Pi.smul_apply,smul_eq_mul,lift,
    Finset.mul_sum,Complex.ofReal_sum,Complex.ofReal_mul]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

theorem collect_zero (sig : SignedSuffix d m X) {C : Shape n} (U : Tableau C)
    (Y : Tableau B) (pre : Extends U Y) (bad : ¬ Valid d C.val B.val) :
    collect start len g s d B X Y = 0 := by
  by_contra nz
  exact bad (SignedSuffix.support U _ (collect_signed start len g s d B X sig) rfl Y pre nz)

end Fourier.DiagramWindow.InputStrip.Placement

namespace Fourier.DiagramWindow.PhysicalStream
open Contents Strip Young Young.SignedInduction Young.StripSeed
open InputStrip (Placement lower sourceVector)
open OutputStrip (base)

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (orient s R) (orient s S))
  (P : (nodes c).table.normalized.In h) (len : R.card = (lower c P).card + k)
  (V : Tableau (base (lower c P))) (g : GroupN S.card) (B : Shape (S.card+h))

theorem transfer_signed :
    SignedSuffix (dualSign s) S.card
      (Placement.collect (show (lower c P).card ≤ S.card from Finset.card_le_card (incoming c P).le)
        len g s (dualSign s) B (sourceVector c P len V)) :=
  Placement.collect_signed _ len g s (dualSign s) B _
    (vector_signed (κ := base (lower c P)) (ν := base R) (InputStrip.valid c P) len V)

theorem transfer_zero {D : Shape S.card} (T : Tableau D) (Y : Tableau B)
    (pre : Extends T Y) (bad : ¬ Valid (dualSign s) D.val B.val) :
    (∑ p : Placement k h, ∑ W : Tableau (base R),
      (entry s W Y ((stream c P len p).perm g h le_rfl) : ℂ) *
        ((p.weight (dualSign s) * sourceVector c P len V W : ℝ) : ℂ)) = 0 := by
  have start : (lower c P).card ≤ S.card := Finset.card_le_card (incoming c P).le
  refine (Placement.collect_apply start len g s (dualSign s) B (sourceVector c P len V) Y).symm.trans ?_
  rw [Placement.collect_zero start len g s (dualSign s) B _
    (vector_signed (κ := base (lower c P)) (ν := base R) (InputStrip.valid c P) len V)
    T Y pre bad,Complex.ofReal_zero]

end Fourier.DiagramWindow.PhysicalStream
