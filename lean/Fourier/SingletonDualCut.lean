import Fourier.SingletonDualStep

/-!
# Reflection of the entire geometric prefix

The initial relation is inversion of the basis permutation. Since it
intertwines each stage, all common-height column actions are reflected
common-reach row actions, including when a band straddles the frontier.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip Arbitrary BandKernel.Transport

variable {n k : ℕ} {a b d : Frontier} {c : Cell} {cs ds : List Cell} {s : Orientation}

def reflected (s : Orientation) (a : Frontier) (cs : List Cell) :=
  (Mirror.canonical a cs).labels s

private theorem any_start (av : Reachable n (initial n n) cs) (v : GroupN n → ℂ)
    (x : (grid s).Cut (initial n n) cs) :
    anyCut s av v x = v (native s n
      (orderEquiv _ _ (av.perm (.start n)) x)) := by
  have p := (Reachable.start n).perm av
  rw [anyCut_path s av (.nil _) p]
  simp only [byRoute,LinearEquiv.trans_apply]
  rw [circuit_nil s n]
  rfl

private theorem native_turn (X Y : Start s n)
    (eq : ∀ c, booked X.bits c = booked Y.bits c.swap) :
    native s n X = (native s n Y)⁻¹ := by
  apply Equiv.ext
  intro i
  let j := native s n X i
  have e := eq (j.val,i.val)
  rw [native_mark X j i,if_pos (show native s n X i = j from rfl),
    show (j.val,i.val).swap = (i.val,j.val) from rfl,native_mark Y i j] at e
  change j = (native s n Y).symm i
  apply (native s n Y).injective
  rw [Equiv.apply_symm_apply]
  split at e
  next z => exact z
  next => contradiction

private theorem start_pair (av : Reachable n (initial n n) cs)
    (bv : Reachable n b ds) (f : Mirror (initial n n) cs b ds)
    (v : GroupN n → ℂ) (x : (grid s).Cut (initial n n) cs) :
    anyCut s av v x = anyCut s bv (fun p => v p⁻¹) (f.labels s x) := by
  have eb := f.path
  rw [turn_initial] at eb
  subst b
  rw [any_start,any_start]
  apply congrArg v
  refine native_turn _ _ fun c => ?_
  change booked (reorderBits (av.perm (.start n)) x.bits) c = booked (reorderBits (bv.perm (.start n)) (f.labels s x).bits) c.swap
  rw [order_booked,order_booked,f.booked]
  rfl

def DualAt (s : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ) : Prop :=
  ∀ x, anyCut s av v x = anyCut s av.turn (fun p => v p⁻¹) (reflected s a cs x)

theorem DualAt.advance {av : Reachable n a (c::cs)} {v : GroupN n → ℂ}
    (h : DualAt s av v) (adj : Adjacent n c a b) : DualAt s (av.advance adj) v := by
  intro y
  let adj' := flip_adjacent av adj
  have bv : Reachable n (turn a) (c.swap::transposed cs) := av.turn
  rw [anyCut_step s av adj,anyCut_step s bv adj']
  exact mirror_stage (Mirror.canonical a (c::cs)) (Mirror.canonical b cs) av bv adj adj'
    _ _ h y

theorem DualAt.traverse {av : Reachable n a (ds ++ cs)} {v : GroupN n → ℂ}
    (h : DualAt s av v) (p : Route n a ds b) : DualAt s (av.traverse p) v := by
  induction p with
  | nil => exact h
  | cons u p ih => exact ih (h.advance u)

theorem anyCut_turn (av : Reachable n a cs) (v : GroupN n → ℂ) (x : (grid s).Cut a cs) :
    anyCut s av v x = anyCut s av.turn (fun p => v p⁻¹) (reflected s a cs x) := by
  obtain ⟨d,e,p⟩ := av
  let st := (Reachable.start n).relist e
  have h : DualAt s st v := start_pair st st.turn (Mirror.canonical _ _) v
  exact h.traverse (cs := cs) p x


namespace Slots

variable (A : Slots n k) (s : Orientation)

theorem anyCarrier_turn (av : Reachable n a cs) (g : GroupN k) (v : Space s a cs)
    (x : (grid s).Cut a cs) :
    A.anyCarrier .columns s av g v x =
      A.anyCarrier .rows s av.turn g (renameSpace (reflected s a cs) v)
        (reflected s a cs x) := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  have e : renameSpace (reflected s a cs) (anyCut s av u) =
      anyCut s av.turn (fun p => u p⁻¹) := by
    funext y
    obtain ⟨z,rfl⟩ := (reflected s a cs).surjective y
    rw [renameSpace_apply,Equiv.symm_apply_apply,anyCut_turn av]
  rw [anyCarrier_at,e,anyCarrier_at,anyCut_turn av,Axis.translate_row,Axis.translate_col]
  simp only [mul_inv_rev,inv_inv]

end Slots
end Fourier.RectangleSchedule.UnitGrid
