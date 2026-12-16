import Fourier.SuffixKernel
import Fourier.StripCharacter
import Fourier.StripOrders

/-!
# The signed orbit of an actual pending assignment

A sum over the k! assignments is supported on the original prefix.
Its character singles out the canonical signed line, or forces the
whole sum to be zero. The coefficient along that line is computed
from the norm-one vector with the exact prefix phase convention.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut
open Contents Strip StripSeed Prefix Equiv

variable {n k : ℕ} {μ : Shape n} {ν : Shape (n+k)} {s : Orientation}

def tailBand (n k : ℕ) := band n (n+k) k le_rfl

theorem tail_late (i : Fin k) : n ≤ ((tailBand n k).slot i).val := Nat.le_add_right _ _

theorem tail_fixed (p : GroupN k) : Tail n k ((tailBand n k).embed p) :=
  (tailBand n k).is_tail tail_late p

theorem attach_extends (r : Path μ k ν) (T : Tableau μ) : Extends T (r.attach T) := by
  intro i j e
  rw [show i = j.castAdd k from Fin.ext e,r.attach_box]

theorem attach_coeff (r : Path μ k ν) (v : Valid s μ.val ν.val) (P Q : Tableau μ) :
    vector v rfl P (r.attach P) = vector v rfl Q (r.attach Q) := by
  obtain ⟨τ,l,e⟩ := ordered_surjective v rfl P _ (attach_extends r P)
  obtain ⟨σ,h,f⟩ := ordered_surjective v rfl Q _ (attach_extends r Q)
  have eq : τ = σ := by
    apply Equiv.ext
    intro i
    apply (v.order (length_eq μ ν rfl)).injective
    apply Subtype.ext
    rw [← ordered_box v rfl P τ l, ← ordered_box v rfl Q σ h, e, f]
    exact r.suffix_box P Q _ (tail_late i)
  subst σ
  rw [← e, ← f, ordered_coeff, ordered_coeff]

private theorem prefix_support (p : GroupN k) (Y Z : Tableau ν)
    (nz : (representation _).rep ν ((tailBand n k).embed p) Y Z ≠ 0)
    (a : Fin (n+k)) (ha : a.val < n) : Y.box a = Z.box a := by
  induction p using PermLift.induction generalizing Y Z with
  | one =>
    rw [map_one, (representation _).one, Matrix.one_apply] at nz
    split at nz
    · subst Z; rfl
    · contradiction
  | step p i j adj ih =>
    let A := tailBand n k
    rw [map_mul, Interval.embed_swap, (representation _).mul, Matrix.mul_apply] at nz
    obtain ⟨X,_,hx⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
    rw [ih Y X (left_ne_zero_of_mul hx)]
    by_cases e : X = Z
    · rw [e]
    have hc := right_ne_zero_of_mul hx
    rw [representation_swap ν _ _ (A.adj i j adj)] at hc
    rw [generator_support (A.adj i j adj) X Z e hc a,
      swap_apply_of_ne_of_ne (show a ≠ A.slot i from
        fun eq => (not_lt_of_ge (tail_late i)) (eq ▸ ha))
        (show a ≠ A.slot j from fun eq => (not_lt_of_ge (tail_late j)) (eq ▸ ha))]

def orbit (s : Orientation) (r : Path μ k ν) (P : Tableau μ) : Tableau ν → ℝ :=
  ∑ p : GroupN k, s.character p •
    fun Y => (representation _).rep ν ((tailBand n k).embed p) Y (r.attach P)

theorem orbit_prefix (s : Orientation) (r : Path μ k ν) (P : Tableau μ) :
    FixedPrefix P (orbit s r P) := by
  intro Y nz a b e
  rw [orbit,Finset.sum_apply] at nz
  obtain ⟨p,_,hp⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  rw [prefix_support p Y (r.attach P) (right_ne_zero_of_mul hp) a (by omega)]
  exact attach_extends r P a b e

theorem orbit_signed (s : Orientation) (r : Path μ k ν) (P : Tableau μ) :
    SignedSuffix s n (orbit s r P) := by
  intro a b adj ha
  let A := tailBand n k
  let i : Fin k := ⟨a.val-n,by omega⟩
  let j : Fin k := ⟨b.val-n,by omega⟩
  have ai : a = A.slot i := Fin.ext (Nat.add_sub_of_le ha).symm
  have bj : b = A.slot j := Fin.ext (Nat.add_sub_of_le (show n ≤ b.val by omega)).symm
  have ne : i ≠ j := by simp only [i,j,ne_eq,Fin.mk.injEq]; omega
  rw [← representation_swap ν a b adj, ai, bj, ← Interval.embed_swap, orbit,
    Matrix.mulVec_sum, Finset.smul_sum]
  conv_rhs => rw [← Equiv.sum_comp (Equiv.mulLeft (swap i j))]
  refine Finset.sum_congr rfl fun p _ => ?_
  have sign : s.phase * s.character (swap i j * p) = s.character p := by
    cases s <;> simp [Orientation.phase,Orientation.character,Perm.sign_swap ne]
  rw [Matrix.mulVec_smul, smul_smul, Equiv.coe_mulLeft, sign, map_mul, (representation _).mul]
  rfl

theorem character_cancel (s : Orientation) (p : GroupN k) :
    s.character p * s.character p⁻¹ = 1 := by
  cases s with
  | horizontal => exact one_mul _
  | vertical =>
    change (((Perm.sign p : ℤ) : ℝ) * (↑(Perm.sign p⁻¹ : ℤ) : ℝ)) = 1
    rw [← Int.cast_mul, ← Units.val_mul, ← Perm.sign_mul, mul_inv_cancel, map_one]
    simp

theorem orbit_dot (v : Valid s μ.val ν.val) (r : Path μ k ν) (P : Tableau μ) :
    vector v rfl P ⬝ᵥ orbit s r P = (k.factorial : ℝ) * vector v rfl P (r.attach P) := by
  let A := tailBand n k
  rw [orbit, dotProduct_sum]
  have step (p : GroupN k) :
      vector v rfl P ⬝ᵥ (s.character p • fun Y => (representation _).rep ν (A.embed p) Y (r.attach P)) =
        vector v rfl P (r.attach P) := by
    have h : (representation _).rep ν (A.embed p⁻¹) *ᵥ vector v rfl P =
        s.character p⁻¹ • vector v rfl P :=
      A.permute s (eigen ν (fill v rfl P)) ν (v.separated _) _
    rw [map_inv, (representation _).inv] at h
    rw [dotProduct_smul, smul_eq_mul, dotProduct_comm]
    change s.character p * (((representation _).rep ν (A.embed p))ᵀ *ᵥ
      vector v rfl P) (r.attach P) = _
    rw [h, Pi.smul_apply, smul_eq_mul, ← mul_assoc, character_cancel, one_mul]
  simp only [← show A = tailBand n k from rfl, step, Finset.sum_const, Finset.card_univ,
    GroupN, Fintype.card_perm, Fintype.card_fin, nsmul_eq_mul]

theorem orbit_valid (v : Valid s μ.val ν.val) (r : Path μ k ν) (P : Tableau μ) :
    orbit s r P = ((k.factorial : ℝ) * vector v rfl P (r.attach P)) • vector v rfl P := by
  rw [← orbit_dot]
  exact vector_projection v rfl P _ (orbit_prefix _ _ _) (orbit_signed _ _ _)

theorem orbit_invalid (bad : ¬ Valid s μ.val ν.val) (r : Path μ k ν) (P : Tableau μ) :
    orbit s r P = 0 :=
  zero_of_invalid rfl (orbit_prefix _ _ _) (orbit_signed _ _ _) bad

end Fourier.Young.Cut
