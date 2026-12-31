import Fourier.StaircaseCauchyReverse

/-!
# Mixing star and square events on one public word

A spectator register may distinguish events of different types, degrees
and ranks, even when their classical records coincide. The same word
runs on all of them. Spectators cost no gates.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open CliffordT.Synthesis
open Particle.Tagged (guarded)

variable {a : Plan} {q : ℕ} (enough : Deck.width (plan a) + scratch (guarded (plan a)) ≤ q)

def promote {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y) : Strict (plan a) X Y :=
  { S with
    x_grid := fun i => (S.x_grid i).trans_le
      (Nat.pow_le_pow_right (by decide) (show a.d ≤ (plan a).d from
        (Nat.le_add_right _ _).trans (Nat.le_succ _)))
    y_grid := fun j => (S.y_grid j).trans_le
      (Nat.pow_le_pow_right (by decide) (show a.d ≤ (plan a).d from
        (Nat.le_add_right _ _).trans (Nat.le_succ _)))
    cap := Nat.le_succ_of_le S.cap }

inductive Event : State (q+Deck.size (plan a)) → State (q+Deck.size (plan a)) → Prop
  | star {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
      (S : Strict a X Y) {l : ℕ} (small : l ≤ a.K)
      (x : Exterior.Space (Exterior.Basis (Option Y) l)) : Event
        (Control.embed (Deck.initial (promote S)) q
          (Antisym.sector (plan a) (Deck.fit enough) (Star.cap (promote S)) (degree small) x))
        (Control.embed (Deck.initial (promote S)) q
          (Antisym.sector (plan a) (Deck.fit enough) (promote S).cap (degree small)
            ((compound l (promote S).geom.matrix).toEuclideanLin x)))
  | square {I : Type} [Fintype I] [LinearOrder I] (S : Fmm.Square a I)
      {l : ℕ} (small : l ≤ a.K) (x : Exterior.Space (Exterior.Basis I l)) : Event
        (Control.embed (Deck.initial (lifted S)) q
          (Antisym.sector (plan a) (Deck.fit enough) (Star.cap (lifted S)) (degree small) (raise x)))
        (Control.embed (Deck.initial (lifted S)) q
          (Antisym.sector (plan a) (Deck.fit enough) (lifted S).cap (degree small)
            (raise ((compound l S.geom.matrix).toEuclideanLin x))))

theorem event (K : Routine) {x y : State (q+Deck.size (plan a))} (h : Event enough x y) :
    dist (eval (Deck.physical K enough) x) y ≤ tol a.r * ‖x‖ := by
  cases h with
  | star S small x =>
    rw [LinearIsometry.norm_map,Antisym.sector_norm]
    have v := Deck.exterior K enough (promote S) (degree small) x
    apply v.trans
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    unfold tol
    apply one_div_le_one_div_of_le (by positivity)
    exact pow_le_pow_right₀ (by norm_num) (Nat.le_succ a.r)
  | square S small x =>
    rw [LinearIsometry.norm_map,Antisym.sector_norm,raise_norm]
    exact square S small enough K x

private theorem parallel {m : ℕ} (G : Circuit m) {I : Type} [Fintype I] {r : ℕ}
    (tag : I ↪ Bits r) (x y : I → State m) {δ : ℝ} (nn : 0 ≤ δ)
    (h : ∀ i, dist (eval G (x i)) (y i) ≤ δ * ‖x i‖) :
    dist (eval (place (Control.front m r) G)
      (∑ i, Control.embed (tag i) m (x i))) (∑ i, Control.embed (tag i) m (y i)) ≤
      δ * ‖∑ i, Control.embed (tag i) m (x i)‖ :=
  Control.combine tag (place (Control.front m r) G) (fun _ => G) x y
    (fun i => Control.place_run (tag i) G) nn h

theorem mixed (K : Routine) {I : Type} [Fintype I] {r : ℕ} (tag : I ↪ Bits r)
    (x y : I → State (q+Deck.size (plan a))) (h : ∀ i, Event enough (x i) (y i)) :
    dist (eval (place (Control.front (q+Deck.size (plan a)) r) (Deck.physical K enough))
      (∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (x i))) (∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (y i)) ≤
      tol a.r * ‖∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (x i)‖ :=
  parallel (Deck.physical K enough) tag x y (tol_nonneg _) (fun i => event enough K (h i))

theorem event_norm {x y : State (q+Deck.size (plan a))} (h : Event enough x y) :
    ‖y‖ = ‖x‖ := by
  cases h with
  | star S small x =>
    rw [LinearIsometry.norm_map,LinearIsometry.norm_map,Antisym.sector_norm,Antisym.sector_norm]
    exact norm_of_columns (compound_columns _ (promote S).orthogonal.1) x
  | square S small x =>
    rw [LinearIsometry.norm_map,LinearIsometry.norm_map,Antisym.sector_norm,Antisym.sector_norm,
      raise_norm,raise_norm,norm_of_columns (compound_columns _ S.orthogonal.1)]

theorem reverse_event (K : Routine) {x y : State (q+Deck.size (plan a))}
    (h : Event enough x y) :
    dist (eval (reverse (Deck.physical K enough)) y) x ≤ tol a.r * ‖y‖ := by
  rw [event_norm enough h,eval_reverse,← (eval (Deck.physical K enough)).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact event enough K h

theorem mixed_reverse (K : Routine) {I : Type} [Fintype I] {r : ℕ} (tag : I ↪ Bits r)
    (x y : I → State (q+Deck.size (plan a))) (h : ∀ i, Event enough (x i) (y i)) :
    dist (eval (place (Control.front (q+Deck.size (plan a)) r) (reverse (Deck.physical K enough)))
      (∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (y i)))
      (∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (x i)) ≤
      tol a.r * ‖∑ i, Control.embed (tag i) (q+Deck.size (plan a)) (y i)‖ :=
  parallel (reverse (Deck.physical K enough)) tag y x (tol_nonneg _)
    (fun i => reverse_event enough K (h i))

theorem mixed_cost (K : Routine) (r : ℕ) :
    (place (Control.front (q+Deck.size (plan a)) r) (Deck.physical K enough)).length ≤
      10^42*(K.factor+1)*a.K*a.D^7 := by
  rw [place_length]
  obtain ⟨h,t⟩ := cost a
  apply (Deck.gates K enough).trans
  calc
    _ ≤ 10^36 * (K.factor+1) * (2*a.K) * (6*a.D)^7 := by gcongr
    _ ≤ _ := by linarith only [Nat.zero_le (K.factor*a.K*a.D^7),Nat.zero_le (a.K*a.D^7)]

end Far
end Fourier.Staircase.Cauchy
