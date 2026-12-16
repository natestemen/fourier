import Fourier.BandFilling
import Fourier.Representation

/-!
# An interval carrying a translated straight diagram

First extend the permutation by the identity outside its interval.
To compare the ambient and local operators, extend each content word
by the common translation inside and the unchanged exterior elsewhere.
The word action commutes with this extension. Restriction to the valid
fillings then gives equality on arbitrary vectors at every group element.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Contents.Band
open Equiv Young Word

variable {n m : ℕ} {μ : Shape n} {ν : Shape m} (B : Band μ ν)

theorem inj_slot : Function.Injective B.slot := by
  intro i j h
  have eq := congrArg Fin.val h
  rw [B.pos, B.pos] at eq
  omega

theorem inj_fill : Function.Injective B.fill := by
  intro S T h
  apply eigen_injective μ
  funext i
  exact add_right_cancel ((B.inside S i).symm.trans (by rw [h, B.inside]))

def embed : GroupN n →* GroupN m :=
  Perm.extendDomainHom (Equiv.ofInjective B.slot B.inj_slot)

theorem embed_on (g : GroupN n) (i : Fin n) :
    B.embed g (B.slot i) = B.slot (g i) :=
  Perm.extendDomain_apply_image g (Equiv.ofInjective B.slot B.inj_slot) i

theorem embed_off (g : GroupN n) (k : Fin m) (h : k ∉ Set.range B.slot) :
    B.embed g k = k :=
  Perm.extendDomain_apply_not_subtype g (Equiv.ofInjective B.slot B.inj_slot) h

private theorem swap_on (i j k : Fin n) :
    swap (B.slot i) (B.slot j) (B.slot k) = B.slot (swap i j k) := by
  simp only [swap_apply_def, B.inj_slot.eq_iff]
  split_ifs <;> rfl

private theorem swap_off (i j : Fin n) (k : Fin m) (h : k ∉ Set.range B.slot) :
    swap (B.slot i) (B.slot j) k = k :=
  swap_apply_of_ne_of_ne (fun he => h ⟨i,he.symm⟩) (fun he => h ⟨j,he.symm⟩)

theorem embed_swap (i j : Fin n) :
    B.embed (swap i j) = swap (B.slot i) (B.slot j) := by
  ext k
  by_cases h : k ∈ Set.range B.slot
  · obtain ⟨a,rfl⟩ := h
    rw [B.embed_on, B.swap_on]
  · rw [B.embed_off _ _ h, B.swap_off _ _ _ h]

private def pad (S : Tableau μ) (w : W n) : W m :=
  Function.extend B.slot (fun i => w i + B.shift) (eigen ν (B.fill S))

private theorem pad_on (S : Tableau μ) (w : W n) (i : Fin n) :
    B.pad S w (B.slot i) = w i + B.shift :=
  B.inj_slot.extend_apply _ _ i

private theorem pad_off (S : Tableau μ) (w : W n) (k : Fin m) (h : k ∉ Set.range B.slot) :
    B.pad S w k = eigen ν (B.fill S) k :=
  Function.extend_apply' (fun i => w i + B.shift) (eigen ν (B.fill S)) k h

private theorem pad_fill (S T : Tableau μ) :
    B.pad S (eigen μ T) = eigen ν (B.fill T) := by
  funext k
  by_cases h : k ∈ Set.range B.slot
  · obtain ⟨a,rfl⟩ := h
    rw [B.pad_on, B.inside]
  · rw [B.pad_off _ _ _ h, B.outside S T k h]

private theorem pad_swap (S : Tableau μ) (w : W n) (i j : Fin n) :
    B.pad S (Word.flip i j w) = Word.flip (B.slot i) (B.slot j) (B.pad S w) := by
  funext k
  by_cases h : k ∈ Set.range B.slot
  · obtain ⟨a,rfl⟩ := h
    simp only [Word.flip, B.swap_on, B.pad_on]
  · simp only [Word.flip, B.swap_off _ _ _ h, B.pad_off _ _ _ h]

theorem generator_action (i j : Fin n) (hij : i.val + 1 = j.val) (v : Tableau ν → ℝ) :
    (generator ν (B.slot i) (B.slot j) *ᵥ v) ∘ B.fill = generator μ i j *ᵥ (v ∘ B.fill) := by
  let f := Function.extend (eigen ν) v (fun _ => (0:ℝ))
  have full : restrict ν f = v := funext fun a => (eigen_injective ν).extend_apply v (fun _ => (0:ℝ)) a
  have adj : (B.slot i).val + 1 = (B.slot j).val := by rw [B.pos, B.pos]; omega
  funext S
  have part : restrict μ (f ∘ B.pad S) = v ∘ B.fill := by
    funext T
    simp only [restrict, Function.comp_apply, B.pad_fill]
    exact congrFun full (B.fill T)
  rw [← part, ← full, action ν adj, action μ hij]
  have distance : gap (B.slot i) (B.slot j) (eigen ν (B.fill S)) = gap i j (eigen μ S) := by
    simp [gap, B.inside]
  simp only [Function.comp_apply, restrict, step, B.pad_fill, B.pad_swap, distance]

theorem apply_embed (g : GroupN n) (v : Tableau ν → ℝ) :
    ((representation m).rep ν (B.embed g) *ᵥ v) ∘ B.fill =
      (representation n).rep μ g *ᵥ (v ∘ B.fill) := by
  induction g using Fourier.PermLift.induction generalizing v with
  | one => rw [map_one, (representation _).one, (representation _).one,
      Matrix.one_mulVec, Matrix.one_mulVec]
  | step g i j hij ih =>
    have adj : (B.slot i).val + 1 = (B.slot j).val := by rw [B.pos, B.pos]; omega
    rw [map_mul, B.embed_swap, (representation _).mul, (representation _).mul,
      representation_swap _ _ _ adj, representation_swap _ _ _ hij,
      ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ih, B.generator_action i j hij]

theorem entry (g : GroupN n) (S T : Tableau μ) :
    (representation m).rep ν (B.embed g) (B.fill S) (B.fill T) =
      (representation n).rep μ g S T := by
  have he : Pi.single (B.fill T) (1:ℝ) ∘ B.fill = Pi.single T (1:ℝ) := by
    funext a
    simp [Pi.single_apply, B.inj_fill.eq_iff]
  have h := B.apply_embed g (Pi.single (B.fill T) 1)
  rw [he, Matrix.mulVec_single_one, Matrix.mulVec_single_one] at h
  exact congrFun h S

theorem outside_zero (g : GroupN n) (S : Tableau μ) (U : Tableau ν)
    (ho : U ∉ Set.range B.fill) :
    (representation m).rep ν (B.embed g) U (B.fill S) = 0 := by
  have he : Pi.single U (1:ℝ) ∘ B.fill = 0 := by
    funext a
    simp [show B.fill a ≠ U from fun he => ho ⟨a,he⟩]
  have h := B.apply_embed g⁻¹ (Pi.single U 1)
  rw [he, Matrix.mulVec_zero, Matrix.mulVec_single_one, map_inv, (representation _).inv] at h
  exact congrFun h S

end Fourier.Contents.Band
