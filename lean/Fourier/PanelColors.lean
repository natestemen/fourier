import Fourier.PanelRanks

/-!
# Independent pending colors at a Young cut

The pending columns form disjoint intervals of arbitrary multiplicity.
Each color can be renamed independently, leaving the active prefix
fixed. The joint character follows from the individual characters.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Strip Finset

variable {n k : ℕ} {ι : Type}

structure Colors (n k : ℕ) (ι : Type) where
  length : ι → ℕ
  band : ∀ i, Interval (n+k) (length i)
  late : ∀ i j, n ≤ ((band i).slot j).val
  separate : ∀ i l, i ≠ l → ∀ j r, (band i).slot j ≠ (band l).slot r
  cover : ∀ t : Fin (n+k), n ≤ t.val → ∃ i j, (band i).slot j = t

namespace Colors
variable (F : Colors n k ι)

abbrev Slots := Fin n ⊕ (Σ i, Fin (F.length i))

def place : F.Slots → Fin (n+k)
  | .inl t => t.castAdd k
  | .inr ⟨i,j⟩ => (F.band i).slot j

def address : F.Slots ≃ Fin (n+k) := by
  refine Equiv.ofBijective F.place ⟨?_,?_⟩
  · rintro (a|⟨i,j⟩) (b|⟨l,r⟩) e
    · exact congrArg Sum.inl (Fin.ext (congrArg (fun i : Fin (n+k) => i.val) e))
    · have := F.late l r
      change a.castAdd k = (F.band l).slot r at e
      rw [← e,Fin.val_castAdd] at this
      omega
    · have := F.late i j
      change (F.band i).slot j = b.castAdd k at e
      rw [e,Fin.val_castAdd] at this
      omega
    · have eq : i = l := by_contra fun ne => F.separate i l ne j r e
      subst l
      rw [(F.band i).inj e]
  · intro t
    by_cases h : t.val < n
    · exact ⟨.inl ⟨_,h⟩,rfl⟩
    obtain ⟨i,j,e⟩ := F.cover t (not_lt.mp h)
    exact ⟨.inr ⟨i,j⟩,e⟩

abbrev Names := ∀ i, GroupN (F.length i)

def relabel (p : F.Names) : GroupN (n+k) :=
  F.address.symm.trans ((Equiv.sumCongr (Equiv.refl (Fin n)) (Equiv.sigmaCongrRight p)).trans
    F.address)

theorem fixed (p : F.Names) : Tail n k (F.relabel p) := by
  intro j
  change F.relabel p (F.address (.inl j)) = _
  rw [relabel,Equiv.trans_apply,Equiv.symm_apply_apply]
  rfl

theorem on_band (p : F.Names) (i : ι) (j : Fin (F.length i)) :
    F.relabel p ((F.band i).slot j) = (F.band i).slot (p i j) := by
  change F.relabel p (F.address (.inr ⟨i,j⟩)) = _
  rw [relabel,Equiv.trans_apply,Equiv.symm_apply_apply]
  rfl

theorem uniquely {p : F.Names} {b : GroupN (n+k)} (hb : Tail n k b)
    (onBand : ∀ i j, b ((F.band i).slot j) = (F.band i).slot (p i j)) :
    b = F.relabel p := by
  apply Equiv.ext
  intro t
  by_cases h : t.val < n
  · let a : Fin n := ⟨_,h⟩
    exact (hb a).trans (F.fixed p a).symm
  obtain ⟨i,j,rfl⟩ := F.cover t (not_lt.mp h)
  rw [onBand,on_band]

/-- The second Young index carries the alternating character in each
pending interval. The first index is unrestricted. -/
def Alternating (z : Label (n+k) → ℂ) : Prop :=
  ∀ i (p : GroupN (F.length i)), right ((F.band i).embed p) z =
      (((Perm.sign p : ℤ) : ℂ)) • z

private theorem right_product (b c : GroupN (n+k)) (z : Label (n+k) → ℂ) :
    right (b*c) z = right b (right c z) := by
  obtain ⟨v,rfl⟩ := (fourier (n+k)).surjective z
  rw [← fourier_right,← fourier_right,← fourier_right]
  simp only [mul_assoc]

private theorem right_scale (b : GroupN (n+k)) (z : Label (n+k) → ℂ) (r : ℂ) :
    right b (r • z) = r • right b z := by
  funext l
  simp only [right, Pi.smul_apply, smul_eq_mul, Finset.mul_sum,mul_left_comm r]

private theorem assemble {z : Label (n+k) → ℂ} (hz : F.Alternating z) (p : F.Names)
    (J : Finset ι) :
    ∃ b : GroupN (n+k), Tail n k b ∧
      (∀ i j, b ((F.band i).slot j) = (F.band i).slot (if i ∈ J then p i j else j)) ∧
      right b z = (∏ i ∈ J, ((Perm.sign (p i) : ℤ) : ℂ)) • z := by
  induction J using Finset.induction_on with
  | empty =>
    refine ⟨1,fun _ => rfl,by simp,?_⟩
    funext l
    simp [right,(representation _).one,Matrix.one_apply,apply_ite Complex.ofReal,ite_mul]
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
    · rw [right_product,ch,right_scale,show right c z = _ from hz i (p i),
        smul_smul,prod_insert no,mul_comm]

theorem joint [Fintype ι] {z : Label (n+k) → ℂ} (hz : F.Alternating z) (p : F.Names) :
    right (F.relabel p) z = (∏ i, ((Perm.sign (p i) : ℤ) : ℂ)) • z := by
  obtain ⟨b,hb,onBand,ch⟩ := F.assemble hz p univ
  simp only [mem_univ,ite_true] at onBand
  rw [← F.uniquely hb onBand,ch]

end Colors
end Fourier.Young.Cut.Panel
