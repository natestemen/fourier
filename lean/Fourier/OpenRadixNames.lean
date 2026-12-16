import Fourier.OpenRadixSweep

/-!
# Factoring the old-name cleanup into separate character states

The sign of the joint old permutation is the product over the
disjoint runs. Its normalization also factors, so no entangled
ancilla is needed for this register.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Colors
open Equiv Strip Finset

variable {m n : ℕ} {ι : Type} (F : Colors m n ι)

private theorem extend_sign (p : F.Names) (J : Finset ι) :
    ∃ b : GroupN (m+n), Tail m n b ∧
      (∀ i j, b ((F.band i).slot j) = (F.band i).slot (if i ∈ J then p i j else j)) ∧
      Perm.sign b = ∏ i ∈ J, Perm.sign (p i) := by
  induction J using Finset.induction_on with
  | empty => exact ⟨1,fun _ => rfl,by simp,by simp⟩
  | @insert i J no ih =>
    obtain ⟨b,hb,move,ch⟩ := ih
    let c := (F.band i).embed (p i)
    refine ⟨c * b,fun j => ?_,?_,?_⟩
    · rw [Perm.mul_apply,hb]
      exact (F.band i).is_tail (F.late i) _ _
    · intro l j
      rw [Perm.mul_apply,move]
      by_cases e : l = i
      · subst l
        rw [if_neg no,if_pos (mem_insert_self _ _)]
        exact Perm.extendDomain_apply_image _ (Equiv.ofInjective (F.band i).slot (F.band i).inj) _
      have fixed (t : Fin (F.length l)) : c ((F.band l).slot t) = (F.band l).slot t :=
        Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective (F.band i).slot (F.band i).inj)
          (fun ⟨r,eq⟩ => F.separate l i e t r eq.symm)
      simp only [fixed,mem_insert,e,false_or]
    · rw [Perm.sign_mul,ch,prod_insert no]
      exact congrArg (· * _) (Perm.sign_extendDomain _ (Equiv.ofInjective (F.band i).slot (F.band i).inj))

theorem relabel_sign [Fintype ι] (p : F.Names) :
    Perm.sign (F.relabel p) = ∏ i, Perm.sign (p i) := by
  obtain ⟨b,hb,move,ch⟩ := F.extend_sign p Finset.univ
  simp only [mem_univ,ite_true] at move
  rw [← F.uniquely hb move,ch]

theorem relabel_character [Fintype ι] (d : Orientation) (p : F.Names) :
    (d.character (F.relabel p) : ℂ) = ∏ i, (d.character (p i) : ℂ) := by
  cases d with
  | horizontal => simp [Orientation.character]
  | vertical =>
    simp only [Orientation.character,F.relabel_sign]
    have h := map_prod (Units.coeHom ℤ) (fun i => Perm.sign (p i)) Finset.univ
    change ((∏ i, Perm.sign (p i) : ℤˣ) : ℤ) = _ at h
    rw [h,Int.cast_prod,Complex.ofReal_prod]
    rfl

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.RectangleSchedule.Geometry.Shuffle
open Young Contents Strip DiagramWindow InputStrip Edge Inbound
open scoped Fourier.RectangleSchedule.Geometry.Shuffle
variable {r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)
    (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

def oldCols (x : g.OpenInput r q) := family (fun i => perm (g.sign (col i)) (old x i)) q

def ordered : State := ⟨Sorted s x,fun a => normalizedMatching s x a.val.val⟩

include uniform in
theorem names_family (p : (colors x).Names) : namesWave x d p = (oldCols x).amp p := by
  change _ = ∏ i : Fin q, ((g.sign (col i.val)).character (p i) : ℂ) / Law.root (old x i.val)
  rw [namesWave,(colors x).relabel_character,Finset.prod_div_distrib,scale,
    ← Finset.range_eq_Ico,← Fin.prod_univ_eq_prod_range (fun i => Law.root (old x i))]
  refine congrArg (· / _) (Finset.prod_congr rfl fun i _ => ?_)
  rw [uniform i.val i.isLt]

include uniform in
def peel : support (raw s x) ≃ₛ ordered s x ⊗ₛ oldCols x := by
  let E := (sampler s x).supportEquiv.symm.trans (splitDraw s x d uniform)
  refine ⟨E,fun z => ?_⟩
  have e := split_tensor s x d uniform (E z)
  rw [names_family x d uniform] at e
  have h : (splitDraw s x d uniform).symm (E z) = (sampler s x).supportEquiv.symm z :=
    Equiv.symm_apply_apply _ _
  rw [h,← (sampler s x).at_seed] at e
  have hz : (sampler s x).encode ((sampler s x).supportEquiv.symm z) = z.val :=
    congrArg Subtype.val ((sampler s x).supportEquiv.apply_symm_apply z)
  rw [hz] at e
  exact e.symm

include uniform in
/-- Draw the two families of independent signed permutations.
After reversible relabeling the sorted matching is in tensor product
with the two independent families on unmatched slots. -/
def bothAxes : fullRows g r ⊗ₛ fullCols g q ≃ₛ ordered s x ⊗ₛ oldRows x ⊗ₛ oldCols x :=
  (assigned s x).symm.trans (((peel s x d uniform).pair (Wiring.refl _)).trans
    ((Wiring.assoc _ _ _).trans ((Wiring.refl _).pair (Wiring.swap _ _))))

end Fourier.RectangleSchedule.Geometry.Shuffle
