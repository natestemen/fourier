import Fourier.StaircaseParticleOffer

/-!
# The prefix tree and the signed flag use the same workspace

Every lookup, angle, phase and inverse below is a physical gate list.
The two stage widths may be different. Their zero-extended input codes
agree, allowing the entire tail to be reused.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior CliffordT CliffordT.Synthesis Exterior Exterior.Batch Fmm.Rect
variable {m n p q c d k j h g y : ℕ} {T : Type} [Fintype T]

private theorem pad_pad (hm : m ≤ p) (hp : p ≤ q) (x : Bits m) :
    Source.pad hp (Source.pad hm x) = Source.pad (hm.trans hp) x := by
  funext i
  by_cases hi : i.val < p
  · simp [Source.pad,hi]
  · simp [Source.pad,hi,show ¬ i.val < m by omega]

def common (E : LaneMap T n m k) (fit : m ≤ q) := Code.encode (tapeCode fit E.encode)

set_option maxHeartbeats 1200000 in
theorem same_tape (a : Plan) (E : LaneMap T n m k) (fit : m ≤ q)
    (space : m+c+k*d+Ratio.work a j+1 ≤ q) :
    wide space (Ratio.blank a E c d j) = common E fit := by
  apply LinearIsometry.ext
  intro z
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
  simp only [map_sum,map_smul]
  apply Finset.sum_congr rfl
  intro i _
  apply congrArg (_ • ·)
  change Source.embed space (Code.encode (raised (Ratio.work a j)
    (Boolean.Loader.initial E.encode c d)) (EuclideanSpace.basisFun _ ℂ i)) =
    Code.encode (tapeCode fit E.encode) (EuclideanSpace.basisFun _ ℂ i)
  rw [Code.basis,Code.basis,Source.embed_basis]
  apply congrArg (EuclideanSpace.basisFun _ ℂ)
  have zero : Boolean.Loader.initial E.encode c d i =
      Source.pad (show m ≤ m+c+k*d by omega) (E.encode i) := by
    funext l
    change Boolean.layout c (E.encode i) (Boolean.Bank.flatten (fun _ _ => false)) l = _
    simp [Boolean.layout,Boolean.Bank.flatten,Source.pad]
  change Source.pad space (Source.pad (extra _ (Ratio.work a j))
    (Boolean.Loader.initial E.encode c d i)) = Source.pad fit (E.encode i)
  rw [zero,pad_pad,pad_pad]

variable (a : Plan) (K : Routine) (A : Layer m c k h a.d a.R g)
    (E : LaneMap T n m k) (r : Route n a.d g) (D : T → Dictionary h a.d)
    (R : Fmm.Rack a m y h g) (ix : Fin k ↪ Fin (2^h))
    (sel : Fmm.Offer.Selection n a.d g) (rows cols : T → Dictionary h a.d)
    (sw : Layer.wires a m c k h g ≤ q) (fw : Offer.wires a R ix ≤ q)

def pass := place (Source.wires sw) (A.sampler a K E r) ++
  place (Source.wires fw) (Offer.flag a K E R ix sel)

def passMatrix (t : T) := Offer.turn a sel rows cols t * A.walk a r D t

omit [Fintype T] in
theorem pass_iso (t : T) :
    (passMatrix a A r D sel rows cols t)ᴴ * passMatrix a A r D sel rows cols t = 1 :=
  product_iso (Offer.turn_iso a sel rows cols t) (A.sampler_columns a r D t)

set_option maxHeartbeats 800000 in
theorem pass_error (fit : m ≤ q) (valid : A.Represents E r D)
    (ok : R.Represents E sel ix rows cols) (z : Block T k (Bits n)) :
    dist (eval (pass a K A E r R ix sel sw fw) (common E fit z))
      (common E fit (mix (passMatrix a A r D sel rows cols) z)) ≤
      ((a.d:ℝ)+2)*(k*Fmm.Gate.allowance a)*‖z‖ := by
  have e := widen sw (A.sampler_error a K E r D valid) z
  have f := widen fw (Offer.flag_error a K E R ix sel rows cols ok) (mix (A.walk a r D) z)
  have se : wide sw (Layer.code a E c h g) = common E fit :=
    same_tape (c := Layer.room a g h c) (d := Layer.bits a) (j := a.R) a E fit sw
  have fe : wide fw (Offer.code a E R ix) = common E fit :=
    same_tape (c := (R.batch ix).size k) (d := Fmm.Offer.width a)
      (j := Fmm.Operands.digits a) a E fit fw
  rw [se] at e
  rw [fe,mix_norm (A.sampler_columns a r D)] at f
  rw [pass,eval_append,show mix (passMatrix a A r D sel rows cols) z =
    mix (Offer.turn a sel rows cols) (mix (A.walk a r D) z) from mix_mul _ _ _]
  refine (dist_triangle _ (eval (place (Source.wires fw) (Offer.flag a K E R ix sel))
    (common E fit (mix (A.walk a r D) z))) _).trans ?_
  refine le_trans ?_ (show ((a.d:ℝ)+1)*(k*Fmm.Gate.allowance a)*‖z‖ +
    k*Fmm.Gate.allowance a*‖z‖ ≤ ((a.d:ℝ)+2)*(k*Fmm.Gate.allowance a)*‖z‖ by
    linarith only)
  refine add_le_add ?_ f
  rw [(eval _).isometry.dist_eq]
  exact e

end Fourier.Staircase.Particle
