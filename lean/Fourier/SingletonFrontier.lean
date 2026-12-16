import Fourier.SingletonBandAction

/-!
# Band action at every partial column of the public singleton grid

A column may stop at any row. The upper block has advanced one extra
column, the lower block has not. Each common-reach band acts on this
actual intermediate register by the same geometric skew-word formula.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip

variable {s : Orientation} {n i j : ℕ} {a b : Frontier} {c : Cell} {cs ds : List Cell}

def unspent (n i j : ℕ) := ((List.range' i (n-i)).map (fun r => (r,j))) ++
  remainingColumns n n (j+1)

theorem top_unspent (hj : j < n) : unspent n 0 j = remainingColumns n n j := by
  rw [remaining_step n hj]
  simp [unspent,column,List.range_eq_range']

theorem bottom_unspent (n j : ℕ) : unspent n n j = remainingColumns n n (j+1) := by
  simp [unspent]

theorem unspent_step (hi : i < n) (j : ℕ) :
    unspent n i j = (i,j) :: unspent n (i+1) j := by
  unfold unspent
  rw [show n-i = n-(i+1)+1 by omega,List.range'_succ]
  rfl

theorem frontier_ready (hj : j < n) (hi : i ≤ n) :
    Ready n n (frontier n n i j) (unspent n i j) := by
  induction i with
  | zero =>
    rw [at_top n hj,top_unspent hj]
    exact seam_ready n hj.le
  | succ i ih =>
    have h := ih (by omega)
    rw [unspent_step hi j] at h
    exact h.advance (step n j hi)

def tailPath (av : Ready n n a cs) : Path n n a cs (finalPath n n) :=
  Classical.choice (av.remaining.path av)

/-- The geometric state after the chronological prefix ending at this cut. -/
def atCut (s : Orientation) (hj : j ≤ n) (av : Ready n n a cs)
    (v : GroupN (Total s n j) → ℂ) : (grid s).Cut a cs → ℂ :=
  (tailPath av).undo (splits (signs s n)) (Geometry.rectangle (signs s n) (v ∘ sourceAt s hj))

theorem atCut_prefix (s : Orientation) (hj : j ≤ n) (av : Ready n n a cs)
    (p : Segment n n cs (initial n n) ds a) (e : cells n n = ds ++ cs)
    (v : GroupN (Total s n j) → ℂ) :
    atCut s hj av v = p.product (compressed (splits (signs s n)))
      (renameSpace ((grid s).transport rfl e) (v ∘ sourceAt s hj)) := by
  have h := transport_path (signs s n) rfl e (schedule n n) (p.appendPath (tailPath av))
    (v ∘ sourceAt s hj)
  rw [Segment.product_append,LinearMap.comp_apply] at h
  rw [atCut]
  change (tailPath av).undo _ ((schedule n n).product _ _) = _
  rw [h,Path.undo_product]

theorem atCut_seam (s : Orientation) (hj : j ≤ n) (v : GroupN (Total s n j) → ℂ) :
    atCut s hj (seam_ready n hj) v = partialTransform s hj v := by
  rw [atCut,split_rectangle (signs s n) hj,remainder,partialTransform,
    Subsingleton.elim (tailPath (seam_ready n hj)) (seamPath n hj),Path.undo_product]

theorem atCut_back (s : Orientation) (hj : j ≤ n)
    (av : Ready n n a (c::cs)) (adj : Adjacent n c a b) (v : GroupN (Total s n j) → ℂ) :
    atCut s hj av v =
      (splits (signs s n) av adj).back (atCut s hj (av.advance adj) v) := by
  rw [atCut,atCut,Subsingleton.elim (tailPath av) (.cons av adj (tailPath (av.advance adj)))]
  rfl

theorem atCut_step (s : Orientation) (hj : j ≤ n)
    (av : Ready n n a (c::cs)) (adj : Adjacent n c a b) (v : GroupN (Total s n j) → ℂ) :
    (splits (signs s n) av adj).layer (atCut s hj av v) =
      atCut s hj (av.advance adj) v := by
  rw [atCut_back s hj av adj,Split.right_inverse]

namespace RowBand

def Correct (B : RowBand s n j) (a : Frontier) (cs : List Cell) : Prop :=
  ∀ (av : Ready n n a cs) (v : GroupN (Total s n j) → ℂ),
    B.kernel.act (atCut s B.reach av v) =
      atCut s B.reach av (fun u => v (B.p⁻¹ * u))

variable (B : RowBand s n j)

theorem straight : B.Correct (seam n n j) (remainingColumns n n j) := by
  intro av v
  rw [atCut_seam s B.reach,atCut_seam s B.reach,kernel_intertwine]

theorem next (adj : Adjacent n c a b) (av : Ready n n a (c::cs))
    (far : B.kernel.Away c (vertex n c)) (h : B.Correct a (c::cs)) :
    B.Correct b cs := by
  intro _ v
  rw [← atCut_step s B.reach av adj,← BandKernel.commute_cell _ av adj far,h,
    atCut_step]

theorem prev (adj : Adjacent n c a b)
    (far : B.kernel.Away c (vertex n c)) (h : B.Correct b cs) :
    B.Correct a (c::cs) := by
  intro av v
  rw [atCut_back s B.reach av adj,← BandKernel.commute_back _ av adj far,h,
    ← atCut_back]

/-- The common-reach band is contained in the rows that have not yet
crossed the current column. -/
theorem lower (hj : j < n) (le : i ≤ B.a) :
    B.Correct (frontier n n i j) (unspent n i j) := by
  have hfit := B.fit
  have hab := B.valid
  induction i with
  | zero =>
    rw [at_top n hj,top_unspent hj]
    exact B.straight
  | succ i ih =>
    have hi : i < n := by omega
    have av := frontier_ready hj hi.le
    have H := ih (by omega)
    rw [unspent_step hi j] at av H
    apply B.next (step n j hi) av _ H
    exact ⟨image_fixed B.support (Or.inl le),Or.inr (show n-B.a+j < n-i+j by omega)⟩

/-- The band lies in the rows already crossed, so use the following
straight seam and transport the formula backwards. -/
theorem upper (C : RowBand s n (j+1)) (hi : i ≤ n) (le : C.b ≤ i) :
    C.Correct (frontier n n i j) (unspent n i j) := by
  induction hi using Nat.decreasingInduction with
  | self =>
    rw [at_bottom,bottom_unspent]
    exact C.straight
  | of_succ i hi ih =>
    rw [unspent_step hi j]
    apply C.prev (step n j hi) _ (ih (by omega))
    exact ⟨image_fixed C.support (Or.inr le),Or.inl (show n-i+j < n-C.b+(j+1) by omega)⟩

end RowBand
end Fourier.RectangleSchedule.UnitGrid
