import Fourier.OpenSplice

/-!
# Exact cancellation of the common reverse endpoint

A nonempty endpoint can make a thin input column spread over many
physical masks. Here the identical inverse endpoint transform is
removed on both sides of the inner product, before any approximation.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut
open Contents Prefix StripSeed

variable {m k n : ℕ} {A : Shape m} {B : Shape n} (e : n = m+k)

theorem prefix_only (f h : Space m k) (Q : Tableau A) (T S : Tableau B)
    (ext : Extends Q S) (eq : ∀ a V, f a ⟨A,V,Q⟩ = h a ⟨A,V,Q⟩) :
    sweepAt e f ⟨B,T,S⟩ = sweepAt e h ⟨B,T,S⟩ := by
  subst n
  obtain ⟨⟨D,t,W⟩,rfl⟩ := (basis m k B).surjective S
  rw [basis_apply] at ext ⊢
  have old := (SignedInduction.take_eq _ (Nat.le_add_right m k) W
    (attach_extends t W)).symm.trans (SignedInduction.take_eq _ _ Q ext)
  cases old
  change suffix m k f _ = suffix m k h _
  simp only [suffix_kernel,eq]

/-- The input of the shared map is a tableau pair with the specified
right prefix. Its output consists of the mask and the remaining left
tableau. -/
def half (Q : Tableau A) (T S : Tableau B) (a : Mask m k) (V : Tableau A) :=
  reverseAt e (Pi.single (⟨B,T,S⟩ : Label n) 1) a ⟨A,V,Q⟩

theorem half_adjoint (Q : Tableau A) (T S : Tableau B) (ext : Extends Q S)
    (f : Space m k) :
    (∑ a, ∑ V, conj (half e Q T S a V) * f a ⟨A,V,Q⟩) = sweepAt e f ⟨B,T,S⟩ := by
  let v : Space m k := fun a l => atRight Q (fun V => f a ⟨A,V,Q⟩) l
  let z : Label n → ℂ := Pi.single (⟨B,T,S⟩ : Label n) (1 : ℂ)
  have h := sweepAt_parseval e (reverseAt e z) v
  rw [redoAt] at h
  have h1 : (∑ l, conj (z l) * sweepAt e v l) = sweepAt e f ⟨B,T,S⟩ := by
    simp only [z,Pi.single_apply,apply_ite (conj : ℂ → ℂ),map_one,map_zero,
      ite_mul,one_mul,zero_mul,Finset.sum_ite_eq',Finset.mem_univ,if_true]
    exact prefix_only e v f Q T S ext (by intro a V;simp [v,atRight])
  rw [← h1,h]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Fintype.sum_sigma,Fintype.sum_eq_single A]
  · rw [Fintype.sum_prod_type]
    simp [v,atRight,half,z,mul_ite]
  · intro D hn
    simp [v,atRight,hn]


theorem half_cancel (Q : Tableau A) (T S : Tableau B) (ext : Extends Q S)
    (w : Label n → ℂ) :
    (∑ a, ∑ V, conj (half e Q T S a V) * reverseAt e w a ⟨A,V,Q⟩) = w ⟨B,T,S⟩ := by
  rw [half_adjoint e Q T S ext,redoAt]

theorem half_isometry (Q : Tableau A) (T S T' S' : Tableau B) (ext : Extends Q S) :
    (∑ a, ∑ V, conj (half e Q T S a V) * half e Q T' S' a V) =
      if (T,S) = (T',S') then 1 else 0 := by
  have h := half_cancel e Q T S ext (Pi.single ⟨B,T',S'⟩ 1)
  simpa [half,Pi.single_apply] using h

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young Young.StripSeed DiagramWindow Edge
variable {g : Geometry} {r q : ℕ} (x : g.OpenInput r q)

/-- The only factor left after cancellation of the endpoint is the
actual old column chain amplitude, with the first endpoint copied. -/
theorem core_cancel (Q : Fill (chain x 0)) (T S T' : Fill g.right) (ext : Extends Q S) :
    (∑ a, ∑ V, conj (Young.Cut.half (length x (Nat.zero_le q)) Q T S a V) *
      core x T' Q a V) = (if T = T' then 1 else 0) * columnState x Q S := by
  have h := Young.Cut.half_cancel (length x (Nat.zero_le q)) Q T S ext
    (paired g.right (singleRoot T') (columnState x Q))
  rw [paired,paired_apply,singleRoot_eq] at h
  exact h

theorem column_based (Q : Fill (chain x 0)) (S : Fill g.right)
    (nz : columnState x Q S ≠ 0) : Extends Q S := by
  have le := mono x (Nat.zero_le q) le_rfl
  rw [final] at le
  exact UnitGrid.Slice.old_prefix S le (right_ne_zero_of_mul nz)

theorem column_norm (Q : Fill (chain x 0)) :
    (∑ S, conj (columnState x Q S) * columnState x Q S) = 1 := by
  have h := chain_inner (i := q) (B := ⟨g.right,rfl⟩) (g := g.byColumn) (F := chain x)
    (singleRoot Q) (singleRoot Q) (fun _ hj => valid x hj) (final x).symm
  rw [rootDot_single,if_pos rfl] at h
  exact h

/-- The endpoint inverse is a common isometric embedding of old words.
The formula is linear in their signed coefficients and maps each old
word to an explicit column of the same map. -/
theorem core_synthesis (T : Fill g.right) (Q : Fill (chain x 0)) (a : Short x 0)
    (V : Fill (chain x 0)) :
    core x T Q a V =
      ∑ S : Fill g.right, columnState x Q S *
        Young.Cut.half (length x (Nat.zero_le q)) Q T S a V := by
  let B : Shape g.right.card := ⟨g.right,rfl⟩
  let z := fun S : Fill g.right => (Pi.single (⟨B,T,S⟩ : Label g.right.card) 1 :
    Label g.right.card → ℂ)
  have split : paired g.right (singleRoot T) (columnState x Q) =
      ∑ S, columnState x Q S • z S := by
    funext l
    obtain ⟨D,P,Z⟩ := l
    by_cases he : D = B
    · subst D
      simp [paired,pairedAt,z,Finset.sum_apply,singleRoot_eq,Pi.single_apply,B,
        ite_mul,mul_ite,ite_and]
    · simp [paired,pairedAt,show D ≠ (⟨g.right,rfl⟩ : Shape g.right.card) from he,z,he,
        Finset.sum_apply]
  rw [core,split,Young.Cut.reverseAt_sum]
  simp only [Young.Cut.half,z,B,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]


theorem core_inner (Q : Fill (chain x 0)) (T T' : Fill g.right) :
    (∑ a, ∑ V, conj (core x T Q a V) * core x T' Q a V) =
      if T = T' then 1 else 0 := by
  simp_rw [core_synthesis x T Q,map_sum,Finset.sum_mul]
  have step (a : Short x 0) :
      (∑ V, ∑ S : Fill g.right,
        conj (columnState x Q S * Young.Cut.half (length x (Nat.zero_le q)) Q T S a V) *
          core x T' Q a V) =
      ∑ S : Fill g.right, ∑ V, conj (columnState x Q S *
        Young.Cut.half (length x (Nat.zero_le q)) Q T S a V) * core x T' Q a V :=
    Finset.sum_comm
  simp_rw [step]
  rw [Finset.sum_comm]
  conv_rhs =>
    rw [← mul_one (if T = T' then (1:ℂ) else 0)]
    arg 2;rw [← column_norm x Q]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro S _
  by_cases he : columnState x Q S = 0
  · simp [he]
  rw [show (∑ a, ∑ V, conj (columnState x Q S *
      Young.Cut.half (length x (Nat.zero_le q)) Q T S a V) * core x T' Q a V) =
      conj (columnState x Q S) * ∑ a, ∑ V,
        conj (Young.Cut.half (length x (Nat.zero_le q)) Q T S a V) * core x T' Q a V by
        simp only [map_mul,mul_assoc,Finset.mul_sum]]
  rw [core_cancel x Q T S T' (column_based x Q S he)]
  ring

end Fourier.RectangleSchedule.Geometry.Inbound
