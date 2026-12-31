import Fourier.StaircaseCauchyUniform

/-!
# Arithmetic correctness for both one-particle launches

The reference is exactly the product used by the shared physical
sampler and signed flag. Only the bit layout of the input descriptors,
output signals and the two dictionaries is required. The proof covers
arbitrary coherent linear combinations of occupied source labels.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect
open Fmm.Square.Pulse (atLabel)

variable {a : Plan} {n h g m k c : ℕ} {X Y I Z T : Type}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    [Fintype I] [DecidableEq I] [Fintype Z]
    {S : Strict a X Y} {r : Route n a.d g} {s : Fmm.Offer.Selection n a.d g}
    {D P : Dictionary h a.d} {side : Bool}
    {source : I ↪ Bits (a.d+1)} {b : Seeds a I n}

omit [Fintype I] [DecidableEq I] in
theorem Origin.injective (o : Origin a r D P side source b) : Function.Injective b := by
  intro i j e
  exact Prod.ext (Fin.ext ((o.slot i).symm.trans ((congrArg (fun x => (r.command x).slot)
    e).trans (o.slot j)))) (source.injective ((o.label i).symm.trans
      ((congrArg (fun x => (r.command x).query) e).trans (o.label j))))

variable (A : Layer m c k h a.d a.R g) (L R C : T → Dictionary h a.d) (t : T)
    {out : Seeds a (Fmm.Signal X (Option Y)) n}

theorem launch_error
    (tab : Loaded S (R t) (C t)) (o : Origin a r (L t) P A.side source b)
    (v : Fin a.J × I → Z → ℝ) (tree : Tree n (a.d+1) Z)
    (cert : Lane.Certified a r (L t) P A.side tree)
    (agree : ∀ i x, erase tree.wire x = b i → tree.weight x = v i)
    (f : Fin a.J → I → Fmm.Signal X (Option Y) → ℝ)
    (emit : ∀ l i, (calibrated S s (R t) (C t)).toEuclideanLin
      (packet tree (b (l,i)) (v (l,i))) = ∑ y, (f l i y:ℂ) • ket (out (l,y)))
    (z : Exterior.Space I) :
    dist ((Particle.passMatrix a A r L s R C t * fan b).toEuclideanLin z)
      ((atLabel out * Fmm.uniform a f).toEuclideanLin z) ≤
      ((a.d:ℝ)+2)*Fmm.Gate.allowance a*‖z‖ := by
  have blank : ∀ i j, b i (tree.wire j) = false := by rw [cert.wire]; exact o.blank
  let coeff := coefficient a z
  let y := sampled tree b coeff v
  have ey : (calibrated S s (R t) (C t)).toEuclideanLin y =
      (atLabel out * Fmm.uniform a f).toEuclideanLin z := by
    erw [expand_uniform out f z]
    unfold y sampled
    simp only [map_sum,map_smul]
    refine Finset.sum_congr rfl ?_
    rintro ⟨l,i⟩ _
    rw [emit l i]
  have N : ‖initialState b coeff‖ = ‖z‖ := by
    change ‖initialState b (coefficient a z)‖ = _
    rw [← fan_state,norm_of_columns (fan_iso b o.injective)]
  have h := sample_error tree b coeff v blank agree A r L P t cert o.active
  have e := acceptance_error s tab y
  have ny : ‖y‖ = ‖z‖ := (sample_norm tree b coeff v blank agree).trans N
  rw [N] at h
  rw [ny] at e
  rw [← ey,Particle.passMatrix,apply_mul,fan_state,apply_mul]
  refine (dist_triangle _ ((rounded s (R t) (C t)).toEuclideanLin y) _).trans ?_
  have d : ∀ x y, dist ((rounded s (R t) (C t)).toEuclideanLin x)
      ((rounded s (R t) (C t)).toEuclideanLin y) = dist x y := by
    intro x y
    rw [dist_eq_norm_sub,← map_sub,norm_of_columns (rounded_iso s _ _),dist_eq_norm_sub]
  exact (add_le_add ((d _ _).le.trans h) e).trans (by linarith only)

variable {br : Seeds a (Option Y) n} {bl : Seeds a X n}

theorem right_launch (tab : Loaded S (R t) (C t)) (sideR : A.side = true) (dt : L t = R t)
    (o : Origin a r (R t) (C t) true S.colLabel br)
    (w : RightWires a r s br) (f : RightOutput S r s br out)
    (z : Exterior.Space (Option Y)) :
    dist ((Particle.passMatrix a A r L s R C t * fan br).toEuclideanLin z)
      ((atLabel out * Fmm.uniform a S.geom.right).toEuclideanLin z) ≤
      ((a.d:ℝ)+2)*Fmm.Gate.allowance a*‖z‖ :=
  launch_error A L R C t tab (source := S.colLabel) (P := C t)
    (by rw [sideR,dt]; exact o) (fun p => S.geom.row p.1 p.2) (S.rowTree (rows S r))
    (by rw [sideR,dt]; exact row_certified r tab) (row_agree o) _ (right_packet tab o w f) z

theorem left_launch (tab : Loaded S (R t) (C t)) (sideL : A.side = false) (dt : L t = C t)
    (o : Origin a r (C t) (R t) false S.rowLabel bl)
    (w : LeftWires a r s bl) (f : LeftOutput S r bl out)
    (z : Exterior.Space X) :
    dist ((Particle.passMatrix a A r L s R C t * fan bl).toEuclideanLin z)
      ((atLabel out * Fmm.uniform a S.geom.left).toEuclideanLin z) ≤
      ((a.d:ℝ)+2)*Fmm.Gate.allowance a*‖z‖ :=
  launch_error A L R C t tab (source := S.rowLabel) (P := R t)
    (by rw [sideL,dt]; exact o) (fun p => S.geom.col p.1 p.2) (S.colTree (cols S r))
    (by rw [sideL,dt]; exact col_certified r tab) (col_agree o) _ (left_packet _ _ w f) z

end Fourier.Staircase.Cauchy
