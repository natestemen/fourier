import Fourier.PanelTransport

/-!
# Canonical pending representatives and reversible routing

Ordering the positions independently inside every color removes
exactly the pending-name freedom. Reversing the two bands recovers
the initial ordered matching, without an extra history register.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Finset

variable {N n k : ℕ} {ι : Type}

namespace Plan
variable (P : Plan N)

def inverse : Plan N :=
  ⟨P.a,P.a+P.y,P.c,Nat.le_add_right _ _,by
    have := P.ab
    have := P.bc
    unfold y
    omega,P.fit⟩

theorem inverse_perm : P.inverse.perm = P.perm⁻¹ := by
  apply eq_inv_of_mul_eq_one_left
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Perm.mul_apply,at_slot,at_slot]
  have := P.ab
  have := P.bc
  simp only [inverse,x,y,Perm.one_apply]
  split_ifs <;> omega

end Plan

namespace Colors
variable (F : Colors n k ι) {a b : Mask n k}

theorem occ_rename (p : F.Names) (a : Mask n k) (i : ι) (j : Fin (F.length i)) :
    F.occurrence (rename (F.relabel p) a) i j = F.occurrence a i (p i j) := by
  rw [occurrence,base_rename (F.fixed _),Perm.mul_apply,on_band]
  rfl

theorem positions_rename (p : F.Names) (a : Mask n k) (i : ι) :
    F.positions (rename (F.relabel p) a) i = F.positions a i := by
  ext t
  simp only [positions,mem_image,mem_univ,true_and,occ_rename]
  exact ((p i).surjective.exists (p := fun r => F.occurrence a i r = t)).symm

theorem occurrence_ext (eq : ∀ i, F.occurrence a i = F.occurrence b i) : a = b := by
  have full (t : Fin (n+k)) (ht : n ≤ t.val) : ((base b)⁻¹ * base a) t = t := by
    obtain ⟨i,j,rfl⟩ := F.cover t ht
    change (base b)⁻¹ (F.occurrence a i j) = _
    rw [eq]
    exact (base b).symm_apply_apply _
  obtain ⟨p,hp,_⟩ := (Prefix.stabilizer_iff _).mp full
  have same : (a,(1 : GroupN n)) = (b,p) := by
    apply (pack n k).injective
    rw [pack_mul b,hp,mul_inv_cancel_left]
    rfl
  exact (Prod.mk.inj same).1

theorem ordered_ext (ha : F.Ordered a) (hb : F.Ordered b)
    (eq : ∀ i, F.positions a i = F.positions b i) : a = b := by
  apply F.occurrence_ext
  intro i
  apply (ha i).range_inj (hb i) |>.mp
  simpa only [positions,coe_image,coe_univ,Set.image_univ] using
    congrArg (fun U : Finset (Fin (n+k)) => (U : Set (Fin (n+k)))) (eq i)

theorem exists_order (a : Mask n k) : ∃ p : F.Names, F.Ordered (rename (F.relabel p) a) := by
  have one (i : ι) : ∃ p : GroupN (F.length i), StrictMono (F.occurrence a i ∘ p) := by
    let U := F.positions a i
    have sz : U.card = F.length i := by
      rw [show U = univ.image (F.occurrence a i) from rfl,
        card_image_of_injective _ (F.occ_inj a i),card_univ,Fintype.card_fin]
    have mem (j : Fin (F.length i)) : ∃ t, F.occurrence a i t = U.orderEmbOfFin sz j := by
      obtain ⟨t,_,e⟩ := mem_image.mp (U.orderEmbOfFin_mem sz j)
      exact ⟨t,e⟩
    choose p e using mem
    have inj : Function.Injective p := fun u v he => (U.orderEmbOfFin sz).injective
      ((e u).symm.trans ((congrArg _ he).trans (e v)))
    refine ⟨Equiv.ofBijective p (Finite.injective_iff_bijective.mp inj),?_⟩
    change StrictMono (F.occurrence a i ∘ p)
    rw [show F.occurrence a i ∘ p = U.orderEmbOfFin sz from funext e]
    exact (U.orderEmbOfFin sz).strictMono
  choose p hp using one
  refine ⟨p,fun i => ?_⟩
  rw [show F.occurrence (rename (F.relabel p) a) i = F.occurrence a i ∘ p i from
    funext (F.occ_rename p a i)]
  exact hp i

theorem unroute (P : Plan (n+k)) (ha : F.Ordered a) :
    F.route P.inverse (F.route P a) = a := by
  apply F.ordered_ext (F.ordered_route _ _ (F.ordered_route _ _ ha)) ha
  intro i
  rw [route_positions,route_positions,Plan.inverse_perm,image_image]
  simp

abbrev Canonical := {a : Mask n k // F.Ordered a}

def routing (P : Plan (n+k)) : F.Canonical ≃ F.Canonical where
  toFun a := ⟨F.route P a.val,F.ordered_route P a.val a.property⟩
  invFun b := ⟨F.route P.inverse b.val,F.ordered_route P.inverse b.val b.property⟩
  left_inv a := Subtype.ext (F.unroute P a.property)
  right_inv b := by
    apply Subtype.ext
    apply F.ordered_ext (F.ordered_route _ _ (F.ordered_route _ _ b.property)) b.property
    intro i
    rw [route_positions,route_positions,Plan.inverse_perm,image_image]
    simp

end Colors
end Fourier.Young.Cut.Panel
