import Fourier.StaircaseSweepMobile

/-!
# Full clean-register error of the moving sweep

All moves are exact on their promised basis states. They are still
unitaries on the full register, so leaked components incur no further
factor in the hybrid argument.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.Grid
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {b m N p t r q : ℕ} {g : Geometry}
    {a u f : Frontier} {c : Cell} {cs : List Cell}
    {V : Cache m} {signs : g.Opposite r q} (D : Grid V b N p t signs)

include D in
theorem enough (av : Ready r q a (c::cs)) : cs.length ≤ bitReserve b := by
  obtain ⟨done,h,_⟩ := av
  have e := congrArg List.length h
  rw [List.length_append,List.length_cons,cell_count] at e
  have := D.room
  omega

theorem error (path : Path r q a cs f) (av : Ready r q a cs)
    (i : ℕ) (hi : i ≤ r+q) (x : g.Cut a cs → ℂ) :
    dist (eval (D.words path av i) (V.record b i x))
      (V.record b 0 (Machine.action signs path x)) ≤
        (cs.length:ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  induction path generalizing i with
  | nil =>
    rw [words,D.edge.transport av i 0 hi (Nat.zero_le _)]
    simp [Machine.action,Path.product]
  | @cons a u f c cs h adj tail ih =>
    let y := (splits signs h adj).layer x
    let j := vertex r c
    let G := D.words tail (h.advance adj) j
    rw [words,eval_append,eval_append,D.edge.transport h i _ hi (within h),
      Machine.next,List.length_cons]
    have mass : amplitudeNorm y = amplitudeNorm x :=
      Site.preserves (S := ⟨g,r,q,signs,a,u,c,cs,h,adj,D.cap⟩) x
    have first := (D.cell h adj).action D.balance (D.enough h) x
    have rest := ih (h.advance adj) j (within h) y
    rw [mass] at rest
    refine (dist_triangle _ (eval G (V.record b j y)) _).trans ?_
    rw [Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm,
      show ∀ z w, dist (eval G z) (eval G w) = dist z w from (eval G).isometry.dist_eq]
    exact add_le_add rest first

theorem rectangle (x : g.OpenInput r q → ℂ) :
    dist (eval D.executed (recorded b m x)) (recorded b m (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  have h := D.error (schedule r q) (ready_initial r q) 0 (Nat.zero_le _) x
  rw [Cache.home,Cache.home,cell_count] at h
  exact h

end Fourier.Staircase.Sweep.Mobile.Grid
