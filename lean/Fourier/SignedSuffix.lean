import Fourier.SignedOrbit

/-!
# A signed block of the actual singleton network

Prepare the pending masks by assigning all k names to a fixed set
of image positions with the normalized trivial or sign character.
The exact singleton sweeps emit the canonical right strip and act on
the left by the signed induction column. Invalid strips give zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut
open Contents Prefix Strip StripSeed
open SignedInduction (entry entry_valid)

variable {n k : ℕ} {μ : Shape n} {ν : Shape (n+k)}
  (s : Orientation) (a : Mask n k)

def assignment (b : Mask n k) : ℝ :=
  ∑ p : GroupN k, if rename ((tailBand n k).embed p) a = b then
    s.character p / Real.sqrt (k.factorial : ℝ) else 0

def spectator (r : Path μ k ν) (Q : Tableau μ) : ℝ :=
  if v : Valid s μ.val ν.val then vector v rfl Q (r.attach Q) else 0

theorem assignment_action (r : Path μ k ν) (P : Tableau μ) (Y : Tableau ν) :
    (∑ b : Mask n k, assignment s a b * (representation _).rep ν (base b) Y (r.attach P)) =
      ((representation _).rep ν (base a) *ᵥ orbit s r P) Y / Real.sqrt (k.factorial : ℝ) := by
  simp only [assignment, Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm, orbit, Matrix.mulVec_sum, Finset.sum_apply, Finset.sum_div]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.sum_ite_eq, if_pos (Finset.mem_univ _), base_rename (tail_fixed p),
    (representation _).mul, Matrix.mulVec_smul, Pi.smul_apply, smul_eq_mul, div_mul_eq_mul_div]
  rfl

theorem assignment_kernel (r : Path μ k ν) (P Q : Tableau μ) (Y : Tableau ν) :
    scale ν / scale μ *
      (∑ b : Mask n k, assignment s a b * (representation _).rep ν (base b) Y (r.attach P)) =
      spectator s r Q * entry s P Y (base a) := by
  rw [assignment_action]
  by_cases v : Valid s μ.val ν.val
  · rw [orbit_valid v, Matrix.mulVec_smul, Pi.smul_apply, smul_eq_mul, attach_coeff r v P Q,
      spectator, dif_pos v, entry_valid v rfl, SignedInduction.column, Pi.smul_apply,
      smul_eq_mul, ← scale_ratio]
    have hp := Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.factorial_pos k) : (0:ℝ) < k.factorial)
    have he := Real.sq_sqrt (show (0:ℝ) ≤ k.factorial by positivity)
    field_simp
    ring_nf
    rw [he]
    ring
  · rw [orbit_invalid v, Matrix.mulVec_zero, Pi.zero_apply, zero_div, mul_zero, spectator,
      dif_neg v, zero_mul]

def signedInput (f : Label n → ℂ) : Space n k :=
  fun b l => (assignment s a b : ℂ) * f l

theorem signed_suffix (f : Label n → ℂ) (r : Path μ k ν) (Q : Tableau μ) (Y : Tableau ν) :
    suffix n k (signedInput s a f) ⟨ν,Y,r.attach Q⟩ =
      (spectator s r Q : ℂ) * ∑ P : Tableau μ, (entry s P Y (base a) : ℂ) * f ⟨μ,P,Q⟩ := by
  rw [suffix_kernel, Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun P _ => ?_
  rw [← mul_assoc, ← Complex.ofReal_mul, ← assignment_kernel, Finset.mul_sum,
    Complex.ofReal_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [signedInput, Complex.ofReal_mul]
  ring

theorem assignment_injective :
    Function.Injective (fun p : GroupN k => rename ((tailBand n k).embed p) a) := by
  intro p q eq
  have e := congrArg base eq
  simp only [base_rename (tail_fixed p), base_rename (tail_fixed q), mul_right_inj] at e
  apply Equiv.ext
  intro i
  let A := tailBand n k
  apply A.inj
  have hi (g : GroupN k) : A.embed g (A.slot i) = A.slot (g i) :=
    Equiv.Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) i
  rw [← hi,← hi]
  exact DFunLike.congr_fun e _

theorem assignment_at (p : GroupN k) :
    assignment s a (rename ((tailBand n k).embed p) a) =
      s.character p / Real.sqrt (k.factorial : ℝ) := by
  have eq (q : GroupN k) :
      rename ((tailBand n k).embed q) a = rename ((tailBand n k).embed p) a ↔ q = p :=
    (assignment_injective a).eq_iff
  simp [assignment,eq]

theorem assignment_norm : ∑ b : Mask n k, (assignment s a b)^2 = 1 := by
  have hf : (0:ℝ) < k.factorial := by positivity
  have hm : (∑ _ : GroupN k, (1:ℝ) / k.factorial) = 1 := by
    simp [GroupN, Fintype.card_perm, hf.ne']
  rw [← hm]
  symm
  refine Fintype.sum_of_injective _ (assignment_injective a) _ _ ?_ ?_
  · intro b hb
    have h : assignment s a b = 0 :=
      Finset.sum_eq_zero fun p _ => if_neg (fun eq => hb ⟨p,eq⟩)
    rw [h, zero_pow (by decide : 2 ≠ 0)]
  · intro p
    have hc : s.character p ^ 2 = 1 := by
      rw [sq]
      convert character_cancel s p using 2
      cases s <;> simp [Orientation.character]
    rw [assignment_at, div_pow, hc, Real.sq_sqrt hf.le]

end Fourier.Young.Cut
