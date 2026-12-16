import Fourier.SeamSweep
import Fourier.FrontierEnds

/-!
# The signed rectangle is an actual restriction of the Young transform

At rank zero the input is a superposition of permutations obtained by
packing the deletion ranks of the signed assignments. The output is the
two-index expansion in signed strip chains. No extension assumption on
the singleton circuit or its action outside a sector is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young
open Contents

theorem fourier_empty (v : GroupN 0 → ℂ) (l : Label 0) : fourier 0 v l = v 1 := by
  rcases l with ⟨A,P,Q⟩
  have hu (T : Tableau A) : T = P := Tableau.ext fun i => Fin.elim0 i
  have c := Fintype.card_eq_one_iff.mpr (show ∃ t : Tableau A, ∀ y, y = t from ⟨P,hu⟩)
  rw [fourier_apply,Fintype.sum_eq_single 1 (fun p hp => (hp (Subsingleton.elim _ _)).elim),
    (representation _).one,hu Q,c]
  simp

namespace Cut
variable {m N k : ℕ}

/-- With an empty prefix, masks are in bijection with all permutations. -/
def deletions (hm : m = 0) (e : N = m+k) : GroupN N ≃ Mask m k := by
  subst N m
  exact (pack 0 k).symm.trans (Equiv.prodUnique _ _)

theorem sweep_deletions (hm : m = 0) (e : N = m+k) (v : Mask m k → ℂ) (l : Label N) :
    sweepAt e (fun b _ => v b) l = fourier N (v ∘ deletions hm e) l := by
  subst N m
  have h : front 0 k (v ∘ deletions rfl rfl) = fun b _ => v b := by
    funext b t
    change fourier 0 (fun p => v (deletions rfl rfl (pack 0 k (b,p)))) t = v b
    rw [fourier_empty]
    change v (((pack 0 k).symm (pack 0 k (b,1))).1) = v b
    rw [Equiv.symm_apply_apply]
  rw [← h]
  exact congrFun (factorization _) l

end Cut
end Fourier.Young

namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.StripSeed Young.SignedInduction Young.PieriDetour Strip
variable {g : Geometry} {r q n : ℕ}

private theorem bot_of_zero (A : Shape 0) : A.val = ⊥ :=
  YoungDiagram.ext (Finset.card_eq_zero.mp A.property)

theorem rowAtom_empty (s : Orientation) {A B : Shape 0} (P : Tableau A) (Q : Tableau B) :
    rowAtom s P Q = 1 := by
  have eq : B = A := Subtype.ext ((bot_of_zero B).trans (bot_of_zero A).symm)
  subst B
  have v : Valid s A.val A.val := by
    cases s <;> exact ⟨le_rfl,fun _ _ _ h nh => (nh h).elim⟩
  have h := empty_entry rfl rfl s P Q
  have hn : (Young.PieriDetour.dimension A.val : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (tableau_card_pos (⟨A.val,rfl⟩ : Shape A.val.card)).ne'
  rw [entry_valid v (show 0 = 0+0 from rfl),Young.SignedInduction.column,(representation _).one,
    Matrix.one_mulVec] at h
  rw [rowAtom_eq P Q v (show 0 = 0+0 from rfl)]
  simpa [normalization,hn] using congrArg Complex.ofReal h

theorem empty_row (g : Geometry) {F : ℕ → YoungDiagram} (hf : ∀ i, F i = ⊥) (r : ℕ)
    {A : Shape 0} (Y : Tableau A) : g.rowWave F r Y = 1 := by
  induction r generalizing A with
  | zero => rw [rowWave,if_pos ((bot_of_zero A).trans (hf 0).symm)]
  | succ i ih =>
    rw [rowWave,if_pos ((bot_of_zero A).trans (hf _).symm)]
    have he : (F i).card = 0 := by rw [hf]; rfl
    generalize F i = K at he ⊢
    rw [show K = ⊥ from YoungDiagram.ext (Finset.card_eq_zero.mp he)]
    rw [dif_pos (show (⊥ : YoungDiagram).card ≤ 0 from le_rfl)]
    exact (congrArg₂ (· * ·) (ih _) (rowAtom_empty _ _ Y)).trans (one_mul _)

theorem rank_empty (left : g.left = ⊥) : g.rank 0 = 0 := by
  rw [rank,left]
  rfl

theorem empty_pair (left : g.left = ⊥) (right : g.right = ⊥) (x : g.Seam r q 0)
    (l : Label (g.rank 0)) : seamWave x l = 1 := by
  have e (i : ℕ) : x.shape i = ⊥ := by
    obtain ⟨y,rfl⟩ := (g.firstSeam r q).surjective x
    unfold firstSeam
    rw [transport_shapes,empty_table y left right]
  have hz := rank_empty left
  generalize g.rank 0 = m at l hz
  -- The wave is defined independently of the public cardinality.
  have em : m = 0 := by omega
  subst m
  unfold seamWave pairWave colWave
  rw [empty_row g (fun i => e _) r,empty_row g.byColumn e,one_mul]

variable (signs : g.Opposite r q) (left : g.left = ⊥)

/-- The amplitude of each permutation is obtained by unpacking its actual
deletion ranks and evaluating the signed assignments on those ranks. -/
def groupInput (v : g.Cut (initial r q) (cells r q) → ℂ) (p : GroupN (g.rank q)) :=
  ∑ x : g.Cut (initial r q) (cells r q), v x *
    future signs (Nat.zero_le q) (g.firstSeam r q x)
      (Young.Cut.deletions (rank_empty left) (g.rank_rest (Nat.zero_le q)) p)

theorem fourier_rectangle (right : g.right = ⊥)
    (v : g.Cut (initial r q) (cells r q) → ℂ) (l : Label (g.rank q)) :
    Young.fourier (g.rank q) (groupInput signs left v) l =
      ∑ y, rectangle signs v y * finishWave y l := by
  let b : g.Pending q 0 → ℂ := fun p =>
    ∑ x, v x * future signs (Nat.zero_le q) (g.firstSeam r q x) p
  have h : encoded signs (Nat.zero_le q) (renameSpace (g.firstSeam r q) v) =
      fun p _ => b p := by
    funext p t
    rw [encoded,← Equiv.sum_comp (g.firstSeam r q)]
    simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,renameSpace_apply,
      Equiv.symm_apply_apply,encodeSeam,empty_pair left right,mul_one]
    rfl
  rw [← sweep_rectangle signs right,h,Young.Cut.sweep_deletions (rank_empty left)]
  rfl

end Fourier.RectangleSchedule.Geometry
