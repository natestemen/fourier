import Fourier.PanelHits

/-!
# Horizontal runs at a virtual cut

If the ambient run is invariant under its internal transpositions, the
same condition holds on its active slots. No negative color can occur
twice in a run with nonzero amplitude. Transport preserves the run
character by conjugation, including for several runs within a panel.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv

variable {n k N : ℕ} {ι : Type}

def Positive (U : Finset (Fin N)) (z : Label N → ℂ) : Prop :=
  ∀ i ∈ U, ∀ j ∈ U, left (swap i j) z = z

theorem left_mul (g f : GroupN N) (z : Label N → ℂ) :
    left (g * f) z = left g (left f z) := by
  obtain ⟨v,rfl⟩ := (fourier N).surjective z
  rw [← fourier_left,← fourier_left,← fourier_left]
  simp only [mul_inv_rev,mul_assoc]

theorem left_one (z : Label N → ℂ) : left 1 z = z := by
  obtain ⟨v,rfl⟩ := (fourier N).surjective z
  rw [← fourier_left]
  simp

theorem positive_transport {U : Finset (Fin N)} {z : Label N → ℂ}
    (h : Positive U z) (g : GroupN N) : Positive (U.image g) (left g z) := by
  intro a ha b hb
  obtain ⟨i,hi,rfl⟩ := mem_image.mp ha
  obtain ⟨j,hj,rfl⟩ := mem_image.mp hb
  have e : swap (g i) (g j) * g = g * swap i j := by
    apply Equiv.ext
    intro x
    simp only [Perm.mul_apply,swap_apply_def,g.injective.eq_iff]
    split_ifs <;> rfl
  rw [← left_mul,e,left_mul,h i hi j hj]

variable (a : Mask n k)

theorem active_swap (i j : Fin n) :
    let g := swap (slot a i) (slot a j)
    move g a = a ∧ rank g a = swap i j := by
  let g := swap (slot a i) (slot a j)
  have eq : (move g a,rank g a) = (a,swap i j) := by
    apply (pack n k).injective
    rw [decompose]
    apply Equiv.ext
    intro u
    rw [Perm.mul_apply]
    by_cases late : n ≤ u.val
    · rw [pending _ _ _ late]
      have no (r : Fin n) : base a u ≠ slot a r := fun he =>
        (show u ≠ r.castAdd k from fun e => by rw [e,Fin.val_castAdd] at late; omega)
          ((base a).injective he)
      exact swap_apply_of_ne_of_ne (no _) (no _)
    · let t : Fin n := ⟨u.val,not_le.mp late⟩
      rw [show u = t.castAdd k from rfl,active]
      change swap (slot a i) (slot a j) (slot a t) = slot a (swap i j t)
      simp only [swap_apply_def,(slots_increasing a).injective.eq_iff]
      split_ifs <;> rfl
  exact Prod.mk.inj eq

def live (U : Finset (Fin (n+k))) := univ.filter fun i => slot a i ∈ U

theorem active_positive {U : Finset (Fin (n+k))} {z : Label (n+k) → ℂ}
    (h : Positive U z) : Positive (live a U) (reverse n k z a) := by
  intro i hi j hj
  have eq := action_at (swap (slot a i) (slot a j)) (reverse n k z) a
  obtain ⟨hm,hr⟩ := active_swap a i j
  rw [← acted_reverse,h _ (mem_filter.mp hi).2 _ (mem_filter.mp hj).2,hm,hr] at eq
  exact eq.symm

namespace Colors
variable (F : Colors n k ι) {U : Finset (Fin (n+k))} {z : Label (n+k) → ℂ}

theorem single_hit (hz : F.Alternating z) (h : Positive U z) (nz : reverse n k z a ≠ 0)
    (i : ι) : F.hits a U i ≤ 1 := by
  rw [hits,mass_filter]
  by_contra! many
  obtain ⟨u,hu,v,hv,ne⟩ := one_lt_card.mp many
  have neg := hz i (swap u v)
  rw [Strip.Interval.embed_swap,Perm.sign_swap ne] at neg
  norm_num at neg
  exact nz (two_hits a _ _ (F.late i u) (F.late i v) (by simpa using neg)
    (h _ (mem_filter.mp hu).2 _ (mem_filter.mp hv).2))

theorem run_support (hz : F.Alternating z) (h : Positive U z) (nz : reverse n k z a ≠ 0)
    (P : Plan (n+k)) :
    Positive (live (F.route P a) (U.image P.perm))
      (reverse n k (left P.perm z) (F.route P a)) ∧
    ∀ i, F.hits (F.route P a) (U.image P.perm) i ≤ 1 := by
  refine ⟨active_positive _ (positive_transport h _),fun i => ?_⟩
  rw [route_hits]
  exact F.single_hit a hz h nz i

end Colors
end Fourier.Young.Cut.Panel
