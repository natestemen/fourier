import Fourier.StaircaseParticleLaunch

/-!
# A sufficient one-lane test for the compiled exterior launches

The input and output circuits have to change the label layout and
prepare or erase the descriptor superposition. Between them we insert
both shared circuits, proving the synthesis promise on the entire bank.
Only the single-particle reference and its clean source columns remain
in the matrix hypotheses.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior CliffordT CliffordT.Synthesis Exterior Exterior.Batch Fmm.Rect

section Price
open Fmm.LaunchCost
variable {T : Type} {m n k q c y : ℕ}
    (a : Plan) (K : Routine) (A : Layer m c k (h a) a.d a.R (g a))
    (E : LaneMap T n m k) (r : Route n a.d (g a))
    (R : Fmm.Rack a m y (h a) (g a)) (ix : Fin k ↪ Fin (2^h a))
    (sel : Fmm.Offer.Selection n a.d (g a))
    (hc : c ≤ 720*a.K*a.D) (hy : y ≤ 720*a.K*a.D)

include hc hy in
theorem pass_budget : Layer.wires a m c k (h a) (g a) ≤ m+10^9*a.K*a.D^4 ∧
    Offer.wires a R ix ≤ m+10^9*a.K*a.D^4 ∧
    ∀ (sw : Layer.wires a m c k (h a) (g a) ≤ q) (fw : Offer.wires a R ix ≤ q),
    (pass a K A E r R ix sel sw fw).length ≤ 2*10^11*(K.factor+1)*a.K*a.D^6 := by
  have hk : k ≤ 2^h a := by simpa using Fintype.card_le_of_injective ix ix.injective
  obtain ⟨s,sw⟩ := Ratio.sampler a K A E r hc hk
  obtain ⟨f,fw⟩ := Offer.bounds a K E R ix sel hy
  refine ⟨sw,fw,fun _ _ => ?_⟩
  rw [pass,List.length_append,place_length,place_length]
  have p := Nat.mul_le_mul_left (10^11*(K.factor+1)*a.K)
    (Nat.pow_le_pow_right a.size_pos (by decide : 5 ≤ 6))
  linarith only [s,f,p]

end Price

namespace Tagged
open Fmm.Square.Pulse (atLabel)
variable {a : Plan} {q t m n c h g y : ℕ} {Y : Type} [Fintype Y] [LinearOrder Y]
    {fit : data a ≤ q} {cap : t ≤ a.K}
    {f : Y ↪ Lane a t} {target : Matrix (Lane a t) Y ℂ}
    (K : Routine) (A : Layer m c (2^a.height) h a.d (guarded a).R g)
    (E : LaneMap (Seeds a) n m (2^a.height)) (r : Route n a.d g)
    (D : Seeds a → Dictionary h a.d) (R : Fmm.Rack (guarded a) m y h g)
    (ix : Fin (2^a.height) ↪ Fin (2^h))
    (sel : Fmm.Offer.Selection n a.d g) (rows cols : Seeds a → Dictionary h a.d)
    (sw : Layer.wires (guarded a) m c (2^a.height) h g ≤ q)
    (fw : Offer.wires (guarded a) R ix ≤ q)

def joint (pre post : Circuit q) :=
  pre ++ pass (guarded a) K A E r R ix sel sw fw ++ reverse post

set_option maxHeartbeats 800000 in
theorem joint_rounded (room : m ≤ q) {pre post : Circuit q} {U : Op (Lane a t)}
    {B C : Matrix (Bits n) (Both a t) ℂ}
    (hu : Uᴴ * U = 1) (hb : Bᴴ * B = 1)
    (enter : Runs (view fit cap) (common E room) pre B 0)
    (leave : Runs (view fit cap) (common E room) post C 0)
    (valid : A.Represents E r D) (ok : R.Represents E sel ix rows cols)
    (lane : ∀ s, passMatrix (guarded a) A r D sel rows cols s * B =
      C * Padding.extend (2^a.height) U)
    (clean : ∀ x, dist ((U * atLabel f).toEuclideanLin x) (target.toEuclideanLin x) ≤
      arithmetic a * ‖x‖) :
    Rounded fit cap (joint K A E r R ix sel sw fw pre post) f target := by
  have e := pass_error (guarded a) K A E r D R ix sel rows cols sw fw room valid ok
  have hrun := join_runs (Padding.columns (N := 2^a.height) U hu) hb enter leave e lane
  refine ⟨U,hu,clean,hrun.weaken ?_⟩
  change 0 + ((a.d : ℝ)+2)*(a.round.K * Fmm.Gate.allowance (guarded a)) + 0 ≤ _
  unfold synthesis arithmetic
  linarith only

end Tagged
end Fourier.Staircase.Particle
