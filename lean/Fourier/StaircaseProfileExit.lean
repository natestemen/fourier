import Fourier.StaircaseProfilePair

/-!
# The image of the two output words

The two tapes always end at the same shape. On nonzero columns
the old paths are exactly the chosen exterior prefixes, so reading
a pair of tableau words discards no part of the output vector.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open Sweep Strip Young Young.StripSeed Young.Cut.Panel Contents
open RectangleSchedule.Geometry RectangleSchedule.UnitGrid

private theorem reduce_peak {m : ℕ} {D : YoungDiagram} (e : D.card = m)
    {E : Type} [AddCommMonoid E] (f : ∀ {k : ℕ} {B : Shape k}, Tableau B → Tableau B → E)
    (off : ∀ (B : Shape m) (P S : Tableau B), B.val ≠ D → f P S = 0) :
    (∑ l : Label m, f l.2.1 l.2.2) = ∑ P : Fill D, ∑ S : Fill D, f P S := by
  subst m
  rw [Fintype.sum_sigma,Fintype.sum_eq_single (⟨D,rfl⟩ : Shape _),Fintype.sum_prod_type]
  · intro B ne
    exact Finset.sum_eq_zero fun i _ => off B i.1 i.2 (fun h => ne (Subtype.ext h))

namespace Exit
variable {n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (z : (W.place.active Y).Ends) (v : W.Crossed Y A d)

theorem rank : (bothPeak W Y A d v).card = W.top Y := by
  have eq := Slice.last_shape (((W.bundle Y A d).lastSeam _ _).symm v)
  rw [Equiv.apply_symm_apply] at eq
  rw [bothPeak,eq]
  exact (Seam.rank_eq _).trans (W.bundle_top Y A d)

def weight {k : ℕ} {B : Shape k} (P S : Tableau B) :=
  (W.bundle Y A d).chainAmp (W.up Y A d v) (W.runs A d false) (singleRoot z.1) P *
    (W.bundle Y A d).byColumn.chainAmp v.shape (W.runs A d true) (singleRoot z.2) S

theorem only_peak {k : ℕ} {B : Shape k} {P S : Tableau B}
    (h : weight W Y A d z v P S ≠ 0) : B.val = bothPeak W Y A d v := by
  by_contra ne
  exact left_ne_zero_of_mul (right_ne_zero_of_mul h) (rowWave_other _ _ _ S ne)

theorem based {B : Shape (W.top Y)} {P S : Tableau B} (h : weight W Y A d z v P S ≠ 0) :
    Extends z.1 P ∧ Extends z.2 S := by
  have l : (W.place.active Y).left.card ≤ W.top Y :=
    (W.place.active Y).rank_mono (Nat.zero_le W.cols.size)
  have r : (W.place.active Y).right.card ≤ W.top Y :=
    (rowRank_mono _ (Nat.zero_le W.rows.size)).trans_eq (W.balance Y).symm
  rw [weight,chainAmp,chainAmp,W.up_zero,v.start] at h
  exact ⟨Slice.old_prefix _ r (right_ne_zero_of_mul (left_ne_zero_of_mul h)),
    Slice.old_prefix _ l (right_ne_zero_of_mul (right_ne_zero_of_mul h))⟩

theorem sum {E : Type} [AddCommMonoid E] [Module ℂ E]
    (f : ∀ {k : ℕ} {B : Shape k}, Tableau B → Tableau B → E) :
    (∑ i, W.outgoingProfile Y A d z v i •
        f (W.printLabel Y z i).2.1 (W.printLabel Y z i).2.2) =
      ∑ P, ∑ S, exitWeight W Y A d z v P S • f P S := by
  trans ∑ l : Label (W.top Y), weight W Y A d z v l.2.1 l.2.2 • f l.2.1 l.2.2
  · refine Fintype.sum_of_injective _ (W.print_injective Y z) _ _ ?_ ?_
    · rintro ⟨B,P,S⟩ off
      change weight W Y A d z v P S • f P S = 0
      suffices weight W Y A d z v P S = 0 by rw [this,zero_smul]
      by_contra nz
      obtain ⟨a,c⟩ := based W Y A d z v nz
      exact off ⟨_,W.print_word Y z a c⟩
    · intro i
      rw [W.chain_output]
      rfl
  · refine reduce_peak (rank W Y A d v)
      (fun P S => weight W Y A d z v P S • f P S) ?_
    intro B P S ne
    have zero : weight W Y A d z v P S = 0 :=
      by_contra fun h => ne (only_peak W Y A d z v h)
    dsimp only
    rw [zero,zero_smul]

end Exit
end Fourier.Staircase.Profile
