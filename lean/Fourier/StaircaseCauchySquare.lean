import Fourier.StaircaseCauchyPorts
import Fourier.StaircaseCauchyShiftRate

/-!
# A square exterior transform with the literal star word

The extra pole is empty at both interfaces. Truncation and
amplification errors each receive half the requested budget.
No filter rotations or extra queries are needed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open Finset
open Fmm.Square.Pulse (atLabel isometry)
variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Fmm.Square a I)
open CliffordT.Synthesis

theorem allowance {l : ℕ} (small : l ≤ a.K) :
    (l : ℝ) * (a.K * tol (bits a)) ≤ tol (a.r+1) := by
  have cap : (a.K:ℝ) ≤ 2^a.f := by
    exact_mod_cast (Nat.le_succ a.K).trans (Layout.ceilLog_cover (a.K+1))
  have cap' : (l:ℝ) ≤ 2^a.f := (Nat.cast_le.mpr small).trans cap
  have h := tol_nonneg (bits a)
  apply (mul_le_mul cap' (mul_le_mul_of_nonneg_right cap h) (by positivity)
    (by positivity)).trans
  unfold tol bits
  rw [pow_add,pow_add]
  exact le_of_eq (by field_simp)

variable {l : ℕ} (small : l ≤ a.K)

def raise (x : Exterior.Space (Exterior.Basis I l)) :=
  (compound l (port I)).toEuclideanLin x

theorem raise_rule (x : Exterior.Space (Exterior.Basis I l)) :
    raise x = (atLabel (occupied (I := I) (l := l))).toEuclideanLin x := by
  rw [raise,port_rule]

theorem raise_norm (x : Exterior.Space (Exterior.Basis I l)) : ‖raise x‖ = ‖x‖ :=
  norm_of_columns (compound_columns _ port_columns) x

include small in
theorem compare (x : Exterior.Space (Exterior.Basis I l)) :
    dist ((compound l (lifted S).geom.matrix).toEuclideanLin (raise x))
      (raise ((compound l S.geom.matrix).toEuclideanLin x)) ≤ tol (a.r+1) * ‖x‖ := by
  have h := compound_error l (actual_columns S) (target_columns S)
    (mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)) (single S) x
  rw [actual,target,compound_mul,compound_mul,apply_mul,apply_mul] at h
  rw [dist_eq_norm_sub]
  exact h.trans (mul_le_mul_of_nonneg_right (allowance small) (norm_nonneg _))

def degree (h : l ≤ a.K) : l ≤ (plan a).K := Nat.le_succ_of_le h

def record := Deck.initial (lifted S)

variable {q : ℕ} (enough : Deck.width (plan a) +
  scratch (Particle.Tagged.guarded (plan a)) ≤ q)

def load (x : Exterior.Space (Exterior.Basis (Option I) l)) :=
  Control.embed (record S) q
    (Antisym.sector (plan a) (Deck.fit enough) (lifted S).cap (degree small) x)

def code (x : Exterior.Space (Exterior.Basis I l)) := load S small enough (raise x)

theorem load_dist (x y : Exterior.Space (Exterior.Basis (Option I) l)) :
    dist (load S small enough x) (load S small enough y) = dist x y := by
  rw [load,load,(Control.embed _ _).isometry.dist_eq,dist_eq_norm_sub,dist_eq_norm_sub]
  rw [← Antisym.sector_norm (plan a) (Deck.fit enough) (lifted S).cap
    (degree small) (x-y)]
  simp only [Antisym.sector,map_sub]

theorem code_norm (x : Exterior.Space (Exterior.Basis I l)) : ‖code S small enough x‖ = ‖x‖ := by
  rw [code,load,LinearIsometry.norm_map,Antisym.sector_norm,raise_norm]

private theorem budget {E : Type} [MetricSpace E] {x y z : E} {b : ℝ} {r : ℕ}
    (h : dist x y ≤ tol (r+1) * b) (g : dist y z ≤ tol (r+1) * b) :
    dist x z ≤ tol r * b := by
  refine (dist_triangle x y z).trans ((add_le_add h g).trans ?_)
  unfold tol
  rw [pow_succ]
  exact le_of_eq (by ring)

set_option maxHeartbeats 300000 in
theorem square (K : Routine) (x : Exterior.Space (Exterior.Basis I l)) :
    dist (eval (Deck.physical K enough)
      (Control.embed (Deck.initial (lifted S)) q
        (Antisym.sector (plan a) (Deck.fit enough) (Star.cap (lifted S)) (degree small) (raise x))))
      (Control.embed (Deck.initial (lifted S)) q
        (Antisym.sector (plan a) (Deck.fit enough) (lifted S).cap (degree small)
          (raise ((compound l S.geom.matrix).toEuclideanLin x)))) ≤ tol a.r * ‖x‖ := by
  have h := Deck.exterior K (X := Option I) (Y := I) (a := plan a)
    (q := q) enough (lifted S) (degree small) (raise x)
  have e : (plan a).r = a.r + 1 := rfl
  rw [e] at h
  rw [raise_norm] at h
  have g := compare S small x
  rw [← load_dist S small enough] at g
  unfold load record at g
  exact budget h g

end Far
end Fourier.Staircase.Cauchy
