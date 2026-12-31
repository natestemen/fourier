import Fourier.StaircaseExteriorRounded
import Fourier.BatchRates

/-!
# Inserting the shared prefix sampler into a launch

The two interface words send a tagged bank into the sampler's wider
layout. They need only be isometries. Reversing the second word on a
noisy state is justified by comparing *before* the physical inverse.
A one-lane identity for each dictionary suffices, including on dummies.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior CliffordT CliffordT.Synthesis Exterior Exterior.Batch

section Interfaces
variable {T α β : Type} [Fintype T] [Fintype α] [Fintype β]
  [LinearOrder α] [LinearOrder β] {k q p : ℕ}
  (space : p ≤ q) {I : Port T k q α} {J : Port T k p β}
  {pre post : Circuit q} {G : Circuit p} {U : Op α} {V : T → Op β}
  {B C : Matrix β α ℂ} {ε δ η : ℝ}

def wide (J : Port T k p β) : Port T k q β := (Source.embed space).comp J

def traverse (pre post : Circuit q) (G : Circuit p) : Circuit q :=
  pre ++ place (Source.wires space) G ++ reverse post

theorem traverse_length (pre post : Circuit q) (G : Circuit p) :
    (traverse space pre post G).length = pre.length + G.length + post.length := by
  simp [traverse,add_assoc]

theorem join_runs {J : Port T k q β} {G : Circuit q} (hu : Uᴴ * U = 1) (hb : Bᴴ * B = 1)
    (enter : Runs I J pre B ε)
    (leave : Runs I J post C η)
    (sampler : ∀ z, dist (eval G (J z)) (J (mix V z)) ≤ δ*‖z‖)
    (lane : ∀ t, V t * B = C * U) :
    Runs I I (pre ++ G ++ reverse post) U (ε + δ + η) := by
  intro z
  have iden : mix V (action B z) = action C (action U z) := by
    change mix V (mix (fun _ => B) z) = _
    rw [← mix_mul,← compose]
    simp only [lane]
    rfl
  have e := sampler (action B z)
  rw [iden,Batch.norm hb] at e
  have f := leave (action U z)
  rw [Batch.norm hu,dist_comm] at f
  rw [eval_append,eval_append,eval_reverse,← (eval post).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,add_mul,add_mul]
  refine (dist_triangle _ _ _).trans (add_le_add ?_ f)
  let w := eval G
  refine (dist_triangle _ (w (J (action B z))) _).trans (add_le_add ?_ ?_)
  · rw [w.isometry.dist_eq]
    exact enter z
  · exact e

theorem widen (sampler : ∀ z, dist (eval G (J z)) (J (mix V z)) ≤ δ*‖z‖)
    (z : Block T k β) :
    dist (eval (place (Source.wires space) G) (wide space J z))
      (wide space J (mix V z)) ≤ δ*‖z‖ := by
  change dist (eval (place (Source.wires space) G) (Source.embed space (J z)))
    (Source.embed space (J (mix V z))) ≤ _
  rw [Source.run,(Source.embed space).isometry.dist_eq]
  exact sampler z

theorem traverse_runs (hu : Uᴴ * U = 1) (hb : Bᴴ * B = 1)
    (enter : Runs I (wide space J) pre B ε)
    (leave : Runs I (wide space J) post C η)
    (sampler : ∀ z, dist (eval G (J z)) (J (mix V z)) ≤ δ*‖z‖)
    (lane : ∀ t, V t * B = C * U) :
    Runs I I (traverse space pre post G) U (ε + δ + η) := by
  exact join_runs hu hb enter leave (widen space sampler) lane

end Interfaces

namespace Tagged
open Fmm.Rect
open Fmm.Square.Pulse (atLabel)
variable {a : Plan} {q t m n c h g : ℕ}
    {Y : Type} [Fintype Y] [LinearOrder Y]
    {fit : data a ≤ q} {cap : t ≤ a.K}
    {f : Y ↪ Lane a t} {target : Matrix (Lane a t) Y ℂ}
    (K : Routine) (A : Layer m c (2^a.height) h a.d (guarded a).R g)
    (E : LaneMap (Seeds a) n m (2^a.height))
    (r : Route n a.d g) (D : Seeds a → Dictionary h a.d)
    (space : Layer.wires (guarded a) m c (2^a.height) h g ≤ q)

def launchWord (pre post : Circuit q) : Circuit q :=
  traverse space pre post (A.sampler (guarded a) K E r)

def samplerPort := wide space (Layer.code (guarded a) E c h g)

set_option maxHeartbeats 800000 in
theorem launch_rounded {pre post : Circuit q} {U : Op (Lane a t)}
    {B C : Matrix (Bits n) (Both a t) ℂ} {ε η : ℝ}
    (hu : Uᴴ * U = 1) (hb : Bᴴ * B = 1)
    (enter : Runs (view fit cap) (samplerPort E space) pre B ε)
    (leave : Runs (view fit cap) (samplerPort E space) post C η)
    (budget : ε + η ≤ a.round.K * Fmm.Gate.allowance (guarded a))
    (valid : A.Represents E r D)
    (lane : ∀ s, A.walk (guarded a) r D s * B = C * Padding.extend (2^a.height) U)
    (clean : ∀ x, dist ((U * atLabel f).toEuclideanLin x) (target.toEuclideanLin x) ≤
      arithmetic a * ‖x‖) :
    Rounded fit cap (launchWord K A E r space pre post) f target := by
  have hrun := traverse_runs space (Padding.columns (N := 2^a.height) U hu) hb
    enter leave (A.sampler_error (guarded a) K E r D valid) lane
  refine ⟨U,hu,clean,hrun.weaken ?_⟩
  change ε + ((a.d : ℝ) + 1) * (a.round.K * Fmm.Gate.allowance (guarded a)) + η ≤ _
  unfold synthesis arithmetic
  linarith only [budget]

open Fmm.LaunchCost

theorem launch_price
    (L : Layer m c (2^a.height) (Fmm.LaunchCost.h (guarded a)) a.d (guarded a).R
      (Fmm.LaunchCost.g (guarded a)))
    (r : Route n a.d (Fmm.LaunchCost.g (guarded a)))
    (fit : Layer.wires (guarded a) m c (2^a.height) (Fmm.LaunchCost.h (guarded a))
      (Fmm.LaunchCost.g (guarded a)) ≤ q)
    (hc : c ≤ 720*(guarded a).K*(guarded a).D)
    (hk : 2^a.height ≤ 2^Fmm.LaunchCost.h (guarded a))
    (pre post : Circuit q) :
    (launchWord K L E r fit pre post).length ≤
      pre.length + 10^11*(K.factor+1)*(guarded a).K*(guarded a).D^6 + post.length := by
  rw [launchWord,traverse_length]
  exact Nat.add_le_add_right (Nat.add_le_add_left
    (Ratio.sampler (guarded a) K L E r hc hk).1 _) _

end Tagged
end Fourier.Staircase.Particle
