import Fourier.ForcedCounts
import Fourier.GridCoordinates

/-!
# The physical mixed window as a small exterior power

On the two signed images we give the complete intertwiner, with
the same row cuts used for the two phase computations. The size of
the arithmetical mode register is independent of the number of ties.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow
open Exterior Finset

variable {R S : YoungDiagram} (c : Compatible R S) {h b n k : ℕ}

section Permutation
variable {A B : Type} (e : A ≃ B) (u : A → Fin k → ℕ)

def signedRank : Matrix B A ℂ :=
  Matrix.of fun x i => if e i = x then prefixSign c (u i) else 0

theorem sign_sq (v : Fin k → ℕ) : prefixSign c v * prefixSign c v = 1 := by
  unfold prefixSign
  rw [← mul_pow]
  simp

theorem sign_columns [Fintype B] [DecidableEq A] :
    (signedRank c e u)ᴴ * signedRank c e u = 1 := by
  ext i j
  simp only [Matrix.mul_apply,Matrix.conjTranspose_apply,signedRank,Matrix.of_apply,
    mul_ite,mul_zero,sum_ite_eq,mem_univ,↓reduceIte]
  rw [Matrix.one_apply,e.injective.eq_iff]
  by_cases eq : i = j
  · subst j
    have starEq : star (prefixSign c (u i)) = prefixSign c (u i) := by simp [prefixSign]
    simp [starEq,sign_sq]
  · simp [eq]

end Permutation

variable (le : Fintype.card (window c).Forced ≤ h)

abbrev residual (h : ℕ) := h - Fintype.card (window c).Forced

def sourceRank := signedRank c
  ((window c).freeIn (windowNodes c) (windowWeights c) le) (inKeys c le)

def targetRank := signedRank c
  ((window c).freeOut (windowNodes c) le) (outKeys c le)

abbrev smallParticle (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n) (p r : ℕ) :
    Matrix (window c).X (WithTop (window c).Y) ℂ :=
  (gridStrict c hr hs hn p r).geom.matrix

variable (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n) (p r : ℕ)

abbrev placedParticle {a : FiniteExterior.Plan} (w : (window c).Placement a) :
    Matrix (window c).X (WithTop (window c).Y) ℂ :=
  (w.strict (windowNodes c) (windowWeights c)).geom.matrix

theorem placed_reduction {a : FiniteExterior.Plan} (w : (window c).Placement a) :
    compound (residual c h) (placedParticle c w) *
        sourceRank c le = targetRank c le * (window c).block h := by
  ext i P
  obtain ⟨Q,rfl⟩ := ((window c).freeOut (windowNodes c) le).surjective i
  simp only [Matrix.mul_apply,sourceRank,targetRank,signedRank,Matrix.of_apply,
    mul_ite, mul_zero,ite_mul,zero_mul,Equiv.apply_eq_iff_eq, sum_ite_eq,sum_ite_eq',
    mem_univ,↓reduceIte]
  rw [(window c).reduced_entry (windowNodes c) (windowWeights c)
      (placedParticle c w) (w.blocks (windowNodes c) (windowWeights c)) le,
    out_parity c le, in_parity c le, ← mul_assoc,sign_sq,one_mul,mul_comm]

theorem grid_reduced :
    compound (residual c (h := h)) (smallParticle c hr hs hn p r) * sourceRank c le =
      targetRank c le * (window c).block h :=
  placed_reduction c le (gridPlacement c hr hs hn p r)

include hs in
theorem residual_bound (P : (window c).In h) :
    residual c h ≤ Nat.sqrt (2*b)+1 :=
  ((window c).residual_cap (windowNodes c) (windowWeights c) P).trans
    ((free_modes c).trans (Nat.succ_le_succ (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 hs))))

include hr hs in
theorem grid_endpoints (P : (window c).In h) (u : Fin (residual c h) → ℕ) :
    (sites c u).card ≤ 5*(Nat.sqrt (2*b)+1) := by
  have a := residual_bound c hs P
  have x := Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 hr)
  have y := Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 hs)
  exact (sites_bound c u).trans (by omega)

theorem source_columns : (sourceRank c le)ᴴ * sourceRank c le = 1 :=
  sign_columns _ _ _

theorem target_columns : (targetRank c le)ᴴ * targetRank c le = 1 :=
  sign_columns _ _ _

end Fourier.DiagramWindow
