import Fourier.PanelOrbits

/-!
# Routing whole columns of the compressed table

A relabeling of the run names accompanies the physical permutation.
This induces a bijection of hit tables, preserving the population of
every orbit, even when some runs or colors are empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Finset

variable {n k N : ℕ} {ι R S : Type} {L : Fin N → R} {D : Fin N → S}

structure Reorder (L : Fin N → R) (D : Fin N → S) (g : GroupN N) where
  names : R ≃ S
  pos : ∀ i, D (g i) = names (L i)

namespace Reorder
variable {g : GroupN N} (u : Reorder L D g)

def symm : Reorder D L g⁻¹ where
  names := u.names.symm
  pos i := by
    obtain ⟨j,rfl⟩ := g.surjective i
    rw [u.pos]
    simp

theorem slots (r : R) : run D (u.names r) = (run L r).image g := by
  ext t
  obtain ⟨i,rfl⟩ := g.surjective t
  rw [g.injective.mem_finset_image,mem_run,mem_run,u.pos,u.names.injective.eq_iff]

include u in
theorem positive {z : Label N → ℂ} (h : Horizontal L z) : Horizontal D (left g z) := by
  intro s
  obtain ⟨r,rfl⟩ := u.names.surjective s
  rw [u.slots]
  exact positive_transport (h r) g

end Reorder

namespace Colors
variable (F : Colors n k ι) {L : Fin (n+k) → R} {D : Fin (n+k) → S}
  {g : GroupN (n+k)} (u : Reorder L D g)

theorem move_table (a : Mask n k) (r : R) :
    F.table D (move g a) (u.names r) = F.table L a r := by
  funext i
  rw [table,u.slots,table,hits,hits]
  exact mass_move _ _ _ (1 : GroupN (F.length i))
    (fun j => move_pending g a _ (F.late i j)) _

def permute (T : F.Record L) : F.Record D := by
  refine ⟨T.val ∘ u.names.symm,?_⟩
  obtain ⟨a,ha⟩ := T.property
  refine ⟨move g a,funext fun s => ?_⟩
  obtain ⟨r,rfl⟩ := u.names.surjective s
  rw [F.move_table u,ha,Function.comp_apply,u.names.symm_apply_apply]

def reindex : F.Record L ≃ F.Record D where
  toFun := F.permute u
  invFun := F.permute u.symm
  left_inv T := Subtype.ext (funext fun r => congrArg T.val (u.names.symm_apply_apply r))
  right_inv T := Subtype.ext (funext fun s => congrArg T.val (u.names.apply_symm_apply s))

theorem reindex_val (T : F.Record L) (r : R) : (F.reindex u T).val (u.names r) = T.val r :=
  congrArg T.val (u.names.symm_apply_apply r)

theorem record_move (a : Mask n k) : F.record D (move g a) = F.reindex u (F.record L a) := by
  apply Subtype.ext
  funext s
  obtain ⟨r,rfl⟩ := u.names.surjective s
  rw [reindex_val]
  exact F.move_table u a r

theorem route_record (P : Plan (n+k)) (u : Reorder L D P.perm) (a : Mask n k) :
    F.record D (F.route P a) = F.reindex u (F.record L a) := by
  rw [route,record_rename,record_move F u]

theorem same_weight (T : F.Record L) : F.weight D (F.reindex u T) = F.weight L T := by
  have eq : (F.fiber L T).card = (F.fiber D (F.reindex u T)).card := by
    refine card_bij (fun a _ => move g a) ?_ ?_ ?_
    · intro a ha
      rw [mem_fiber,record_move F u,(F.mem_fiber L).mp ha]
    · intro a _ b _ e
      exact (undo g a).1.symm.trans ((congrArg (move g⁻¹) e).trans (undo g b).1)
    · intro b hb
      have inv : move g (move g⁻¹ b) = b := by simpa using (undo g⁻¹ b).1
      refine ⟨move g⁻¹ b,?_,inv⟩
      rw [mem_fiber]
      apply (F.reindex u).injective
      rw [← record_move,inv]
      exact (F.mem_fiber D).mp hb
  rw [weight,weight,eq]

variable [Fintype S] [LinearOrder S] [Fintype ι]

/-- On the compressed register the exact transport is just a table
permutation, a scalar phase and the stable exchange on the active words. -/
theorem read_route {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z)
    (out : Monotone D) (P : Plan (n+k)) (u : Reorder L D P.perm) (T : F.Record L) :
    F.read D (left P.perm z) (F.reindex u T) =
      ((-1 : ℂ) ^ F.exponent P (F.chooseMask L T)) •
        left (P.onList (slot (F.chooseMask L T))).perm (F.read L z T) := by
  have moved : F.record D (F.route P (F.chooseMask L T)) = F.reindex u T := by
    rw [F.route_record P u,choose_record]
  have eval := F.read_at D out (u.positive hz) (F.ordered_route P _ (F.choose_order L T))
  rw [moved,F.transport P _ alt,F.same_weight] at eval
  rw [eval,read]
  funext l
  simp only [Pi.smul_apply,smul_eq_mul,left,Finset.mul_sum]
  refine sum_congr rfl fun _ _ => ?_
  ring

end Colors
end Fourier.Young.Cut.Panel
