import Fourier.StaircaseProfilePulse

/-!
# Spectator wires of an endpoint operation

The unitaries act on fixed active fields and preserve an arbitrary
suffix. Equality on each suffix gives a single global operator estimate.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Expand
open CliffordT CliffordT.Rotation Cauchy.Control

variable {q r : ℕ}

def cut (x : State (q+r)) (v : Bits r) : State q :=
  WithLp.toLp 2 (fun a => x (Fin.append a v))

private theorem ext {x y : State (q+r)} (h : ∀ v : Bits r, cut x v = cut y v) : x = y := by
  ext i
  obtain ⟨⟨a,v⟩,rfl⟩ := (Fin.appendEquiv q r).surjective i
  exact congrArg (fun z : State q => z a) (h v)

theorem mass (x : State (q+r)) : ‖x‖^2 = ∑ v : Bits r, ‖cut x v‖^2 := by
  rw [EuclideanSpace.norm_sq_eq,← Equiv.sum_comp (Fin.appendEquiv q r)
    (fun i => ‖x i‖^2),Fintype.sum_prod_type,Finset.sum_comm]
  exact Finset.sum_congr rfl fun v _ => (EuclideanSpace.norm_sq_eq (cut x v)).symm

variable (r) (U : Unitary q)
def apply (x : State (q+r)) : State (q+r) :=
  WithLp.toLp 2 (fun z =>
    let t := (Fin.appendEquiv q r).symm z
    U (cut x t.2) t.1)

theorem on_cut (x : State (q+r)) (v : Bits r) : cut (apply r U x) v = U (cut x v) := by
  ext a
  have h : (Fin.appendEquiv q r).symm (Fin.append a v) = (a,v) :=
    (Fin.appendEquiv q r).symm_apply_apply (a,v)
  simp only [cut,apply,WithLp.ofLp_toLp,h]

def ideal : Unitary (q+r) where
  toFun := apply r U
  invFun := apply r U.symm
  left_inv x := by apply ext (r := r);intro v;rw [on_cut,on_cut,U.symm_apply_apply]
  right_inv x := by apply ext (r := r);intro v;rw [on_cut,on_cut,U.apply_symm_apply]
  map_add' x y := by
    apply ext (r := r)
    intro v
    have add (x y : State (q+r)) : cut (x+y) v = cut x v + cut y v := rfl
    rw [add,on_cut,on_cut,on_cut,add,map_add]
  map_smul' c x := by
    apply ext (r := r)
    intro v
    have smul (x : State (q+r)) : cut (c • x) v = c • cut x v := rfl
    rw [RingHom.id_apply,smul,on_cut,on_cut,smul,map_smul]
  norm_map' x := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [mass,mass x]
    refine Finset.sum_congr rfl fun v _ => ?_
    change ‖cut (apply r U x) v‖^2 = _
    rw [on_cut,U.norm_map]

theorem block (G : Circuit q) (x : State (q+r)) (v : Bits r) :
    cut (eval (place (front q r) G) x) v = eval G (cut x v) := by
  let y : Bits (q+r) := Fin.append (fun _ : Fin q => false) v
  have eq (z : State (q+r)) : cut z v = slice (front q r) y z := by
    ext a
    change z (Fin.append a v) = z (fill _ _ _)
    apply congrArg z.ofLp
    funext i
    cases i using Fin.addCases with
    | left j => exact (Fin.append_left _ _ _).trans (fill_apply (front q r) y a j).symm
    | right j =>
      have off : ¬ ∃ k, front q r k = j.natAdd q := by simp [front,Fin.ext_iff];omega
      rw [fill_outside _ _ _ _ off,Fin.append_right]
      exact (Fin.append_right _ _ _).symm
  rw [eq,slice_eval,eq]

theorem keep {G : Circuit q} {e : ℝ} (he : 0 ≤ e) (h : Switch.Close G U e) :
    Switch.Close (place (front q r) G) (ideal r U) e := by
  intro x
  apply le_of_sq_le_sq _ (by positivity)
  rw [dist_eq_norm_sub,mass,mul_pow,mass x,Finset.mul_sum]
  refine Finset.sum_le_sum fun v _ => ?_
  change ‖cut _ v - cut (apply r U x) v‖^2 ≤ _
  rw [block,on_cut,← dist_eq_norm_sub,← mul_pow]
  exact pow_le_pow_left₀ dist_nonneg (h _) _

variable {r}
theorem apply_embed (v : Bits r) (x : State q) :
    ideal r U (embed v q x) = embed v q (U x) := by
  have yes (x : State q) : cut (embed v q x) v = x := by
    ext i
    exact Code.present (attach v q) x i
  have no (w : Bits r) (ne : w ≠ v) (x : State q) : cut (embed v q x) w = 0 := by
    ext i
    apply Code.outside (attach v q) x (Fin.append i w)
    rintro ⟨a,e⟩
    exact ne (congrArg Prod.snd ((Fin.appendEquiv q r).injective
      (a₁ := (a,v)) (a₂ := (i,w)) e)).symm
  apply ext (r := r)
  intro w
  rw [show ideal r U (embed v q x) = apply r U (embed v q x) from rfl,on_cut]
  by_cases e : w = v
  · rw [e,yes,yes]
  · rw [no _ e,no _ e,map_zero]

end Fourier.Staircase.Profile.Expand
