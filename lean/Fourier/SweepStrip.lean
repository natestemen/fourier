import Fourier.SignedSuffix

/-!
# Signed singleton sweeps on a complete tableau basis

The right tableau is arbitrary. If its prefix does not match the
input tableau, the result vanishes. Otherwise it carries a single
canonical strip. The left input can be any complex vector dependent
on a coherent choice of mask.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents Prefix Strip StripSeed
open SignedInduction (entry)

variable {m k : ℕ} {A : Shape m} {B : Shape (m+k)}
  (s : Orientation) (Q : Tableau A)

def rightStrip (Z : Tableau B) : ℝ :=
  if v : Valid s A.val B.val then vector v rfl Q Z else 0

def atRight (x : Tableau A → ℂ) (l : Label m) : ℂ :=
  if he : l.1 = A then if (he ▸ l.2.2) = Q then x (he ▸ l.2.1) else 0 else 0

private theorem match_path {D : Shape m} (r : Path D k B) (T : Tableau D)
    (pre : Extends Q (r.attach T)) : (⟨D,T⟩ : Σ E : Shape m, Tableau E) = ⟨A,Q⟩ := by
  let hk : m ≤ m+k := Nat.le_add_right _ _
  exact (SignedInduction.take_eq _ hk T (attach_extends r T)).symm.trans
    (SignedInduction.take_eq _ hk Q pre)

theorem sweep_one (a : Mask m k) (x : Tableau A → ℂ) (Y Z : Tableau B) :
    suffix m k (signedInput s a (atRight Q x)) ⟨B,Y,Z⟩ =
      (rightStrip s Q Z : ℂ) * ∑ P : Tableau A, (entry s P Y (base a) : ℂ) * x P := by
  obtain ⟨⟨D,r,T⟩,rfl⟩ := (basis m k B).surjective Z
  rw [basis_apply, signed_suffix]
  by_cases he : (⟨D,T⟩ : Σ E : Shape m, Tableau E) = ⟨A,Q⟩
  · cases he
    simp [atRight, rightStrip, spectator]
  · have z : rightStrip s Q (r.attach T) = 0 := by
      rw [rightStrip]
      split
      · rename_i v
        exact Classical.byContradiction fun nz =>
          he (match_path Q r T (vector_prefix v rfl Q _ nz))
      · rfl
    have left (P : Tableau D) : atRight Q x ⟨D,P,T⟩ = 0 := by
      by_cases h : D = A
      · subst D
        have ne : T ≠ Q := by rintro rfl; exact he rfl
        simp [atRight,ne]
      · simp [atRight,h]
    simp only [z,left,Complex.ofReal_zero,zero_mul,mul_zero,Finset.sum_const_zero]

theorem suffix_sum {ι : Type} [Fintype ι] (f : ι → Space m k) (l : Label (m+k)) :
    suffix m k (∑ i, f i) l = ∑ i, suffix m k (f i) l := by
  let F := (front m k).symm.trans (fourier (m+k))
  have h (w : Space m k) : suffix m k w = F w := by
    obtain ⟨x,rfl⟩ := (front m k).surjective w
    unfold F
    rw [factorization, LinearEquiv.trans_apply, LinearEquiv.symm_apply_apply]
  simp only [h, map_sum, Finset.sum_apply]

theorem sweep_sum {ι : Type} [Fintype ι] (a : ι → Mask m k) (x : ι → Tableau A → ℂ)
    (Y Z : Tableau B) :
    suffix m k (∑ i, signedInput s (a i) (atRight Q (x i))) ⟨B,Y,Z⟩ =
      (rightStrip s Q Z : ℂ) * ∑ i, ∑ P : Tableau A,
        (entry s P Y (base (a i)) : ℂ) * x i P := by
  rw [suffix_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => sweep_one s Q _ _ Y Z

end Fourier.Young.Cut
