import Fourier.BatchControl
import Fourier.FmmLaneLoader

/-!
# Shared lookup followed by all the lane rotations

The physical word knows the register positions, lookup program and
precision parameters only. Its reference angle depends on the
retained dictionary and the individual lane.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch.Ratio
open CliffordT CliffordT.Boolean CliffordT.Rotation CliffordT.Synthesis FiniteExterior Fmm.Rect
variable {m n k c d b j : ℕ} {T : Type} [Fintype T]
    (a : Plan) (K : Routine) (L : Loader m c k d)
    (E : LaneMap T n m k) (u : Fin n) (p : Fin (b+b+1) ↪ Fin d)
    (h : b ≤ 2*j)

def field (m c : ℕ) (p : Fin (b+b+1) ↪ Fin d) (i : Fin k) :=
  p.trans (Loader.port m c k d i)

def layer (w : Fin k ↪ Fin m) : Circuit (m+c+k*d+work a j+1) :=
  surround (work a j) L.word
    (sequence (Loader.target c d w) (fun i => word (field m c p i) h a K))

def blank (c d j : ℕ) := Code.encode (raised (work a j) (Loader.initial E.encode c d))

variable (f : T → Bits n → Bits d)
    (locality : ∀ t z i, L.answer (E.encode (t,z)) i = f t (z i))
    (stable : ∀ t x, f t (CliffordT.flip u x) = f t x)

def theta (t : T) (x : Bits n) := angle (f t x ∘ p)

include locality stable in
omit [Fintype T] in
theorem alignment (t : T) :
    Aligned (fixed (L.loaded E.encode) t) (Loader.target c d (E.wire u)) u (theta p f t)
      (fun i x => angle (x ∘ field m c p i)) := by
  constructor
  · intro _ z i
    exact (layout_input (c := c) (E.encode (t,z)) (Boolean.Bank.flatten (L.answer (E.encode (t,z)))) (E.slot (i,u))).trans (E.read t z i u)
  · intro _ z i
    exact L.equivariant E.encode u (E.wire u) (fun _ _ _ => E.flipAt _ _ _ _) f
      locality stable t z i
  · intro _ z i
    unfold theta
    congr 1
    funext l
    simp only [Function.comp_apply,field,Function.Embedding.trans_apply]
    rw [Function.update_of_ne (Loader.disjoint (E.wire u) i i (p l))]
    exact (L.get E.encode (t,z) i (p l)).trans (congrFun (locality t z i) (p l))

theorem layer_price (w : Fin k ↪ Fin m) :
    (layer a K L p h w).length ≤ 2*L.word.length + k*price a K j := by
  rw [layer,surround_length]
  exact Nat.add_le_add_left
    (collected (Loader.target c d w) (fun i => compiled (field m c p i) h a K)).price _

include locality stable in
theorem layer_error (x : Block T k (Bits n)) :
    dist (eval (layer a K L p h (E.wire u)) (blank a E c d j x))
      (blank a E c d j (mix (fun t => coin u (theta p f t)) x)) ≤
        k*Fmm.Gate.allowance a*‖x‖ := by
  let w := Loader.target c d (E.wire u)
  let V := fun i : Fin k => target (field m c p i) h a
  have e := collected w (fun i => compiled (field m c p i) h a K)
  have exactRef := controlled (I := raised (work a j) (L.loaded E.encode))
    (fun t => coin u (theta p f t)) (placed w V) (by
      intro t z i
      exact step (fixed (L.loaded E.encode) t) w u (theta p f t)
        (fun i => compiled (field m c p i) h a K) (fun i => pair_rule (field m c p i) h a)
        (alignment L E u p f locality stable t) () z i) x
  rw [layer,blank,through (work a j) (L.action E.encode),← exactRef,dist_eq_norm_sub]
  have h' := ContinuousLinearMap.le_of_opNorm_le _ e.error
    (Code.encode (raised (work a j) (L.loaded E.encode)) x)
  rw [LinearIsometry.norm_map] at h'
  exact h'

end Fourier.Exterior.Batch.Ratio
