import Fourier.SingletonPending

/-!
# The right carrier of untouched columns is the physical matching permutation

At the initial cut the statement is ordinary right multiplication of
permutation matrices. For each earlier crossing, legal output relabelings
and their entry equality follow from the actual split. There are no signs,
history labels or residual phases in this part of the action.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip

variable {n k i j : ℕ} {s : Orientation} {a b : Frontier} {cs ds : List Cell}

theorem native_selected (X : Start s n) :
    native s n X = selected (tableEquiv (g := grid s) rfl rfl n n X) := by
  rw [← readTable_eq]
  let T := tableEquiv (g := grid s) rfl rfl n n X
  let e := Equiv.cast (congrArg GroupN (rank_eq s n).symm)
  have eq : Equiv.cast (congrArg GroupN (rank_eq s n)) = e.symm := by
    have aux {a b : ℕ} (h : a = b) :
        Equiv.cast (congrArg GroupN h) = (Equiv.cast (congrArg GroupN h.symm)).symm := by
      subst a; rfl
    exact aux (rank_eq s n)
  change Equiv.cast (congrArg GroupN (rank_eq s n)) (e (readTable T)) = _
  rw [eq,Equiv.symm_apply_apply]

theorem native_mark (X : Start s n) (r t : Fin n) :
    booked X.bits (r.val,t.val) = if native s n X t = r then 1 else 0 := by
  rw [booked,dif_pos (mem_cells.mpr ⟨r.isLt,t.isLt⟩),native_selected]
  change (if marked (tableEquiv (g := grid s) rfl rfl n n X) r t then 1 else 0) = _
  simp only [marked_iff]

theorem native_names {X Y : Start s n} {p : GroupN n} (h : native s n Y * p = native s n X) :
    Named p X Y := by
  refine ⟨funext fun i => (empty_table X rfl rfl i).trans (empty_table Y rfl rfl i).symm,?_⟩
  intro i t
  by_cases e : i < n ∧ t < n
  · let r : Fin n := ⟨i,e.1⟩
    let u : Fin n := ⟨t,e.2⟩
    rw [show t = u.val from rfl,image_at p u,native_mark X r u,native_mark Y r (p u),← h]
    rfl
  · have ne : (i,t) ∉ cells n n := fun q => e (mem_cells.mp q)
    have nf : (i,image p t) ∉ cells n n := fun q =>
      e ⟨(mem_cells.mp q).1,(image_bounded p t).mp (mem_cells.mp q).2⟩
    rw [booked,booked,dif_neg ne,dif_neg nf]

theorem cutMap_initial (s : Orientation) (v : GroupN n → ℂ) :
    cutMap s (ready_initial n n) v = v ∘ native s n := by
  change (tailPath (ready_initial n n)).undo (splits (signs s n))
    ((schedule n n).product (compressed (splits (signs s n))) (v ∘ native s n)) = _
  rw [Subsingleton.elim (tailPath (ready_initial n n)) (schedule n n),Path.undo_product]

namespace Slots

variable (A : Slots n k) (s : Orientation) (g : GroupN k)

theorem waiting_initial : A.Waiting s g (initial n n) (cells n n) := by
  intro av
  let e := ((native s n).trans (Equiv.mulRight (A.perm g)⁻¹)).trans (native s n).symm
  have he (X : Start s n) : native s n (e X) * A.perm g = native s n X := by
    change native s n ((native s n).symm (native s n X * (A.perm g)⁻¹)) * _ = _
    rw [Equiv.apply_symm_apply,inv_mul_cancel_right]
  refine ⟨e,fun X => native_names (he X),?_⟩
  intro v X
  obtain ⟨f,rfl⟩ := (cutMap s av).surjective v
  rw [carrier_at,Axis.translate_col,cutMap_initial,cutMap_initial,
    Function.comp_apply,Function.comp_apply,he]

theorem waiting_route (p : Route n a ds b) (av : Ready n n a (ds ++ cs))
    (fix : ∀ c ∈ ds, image (A.perm g) c.2 = c.2)
    (start : A.Waiting s g a (ds ++ cs)) : A.Waiting s g b cs := by
  induction p with
  | nil => exact start
  | cons adj tail ih =>
    exact ih (av.advance adj) (fun _ h => fix _ (List.mem_cons_of_mem _ h))
      (A.waiting_step s g av adj (fix _ List.mem_cons_self) start)

theorem untouched (av : Ready n n a cs)
    (pending : ∀ r < n, ∀ t < n, A.offset ≤ t → t < A.offset+k → (r,t) ∈ cs) :
    A.Waiting s g a cs := by
  obtain ⟨done,e,h⟩ := av
  apply A.waiting_route s g h
  · rw [← e]
    exact ready_initial _ _
  · intro c hc
    have mem := mem_cells.mp (show c ∈ cells n n by rw [e];exact List.mem_append_left _ hc)
    have nd := RectangleSchedule.unique n n
    rw [e] at nd
    apply image_fixed (A.supported g)
    by_contra! inside
    have later := pending _ mem.1 _ mem.2 inside.1 inside.2
    exact (List.nodup_append.mp nd).2.2 c hc c later rfl
  · rw [← e]
    exact A.waiting_initial s g

theorem column_waiting (av : Ready n n a cs)
    (pending : ∀ r < n, ∀ t < n, A.offset ≤ t → t < A.offset+k → (r,t) ∈ cs) :
    ∃ e : Equiv.Perm ((grid s).Cut a cs),
      (∀ x, Named (A.perm g) x (e x)) ∧
      ∀ v x, A.carrier .columns s av g v (e x) = v x :=
  A.untouched s g av pending av

theorem column_suffix_straight (hj : j ≤ n) (after : j ≤ A.offset) :
    A.Waiting s g (seam n n j) (remainingColumns n n j) :=
  A.untouched s g (seam_ready n hj) (fun _ r _ t h _ => remaining_mem.mpr ⟨r,after.trans h,t⟩)

theorem column_suffix (hj : j < n) (hi : i ≤ n) (after : j < A.offset) :
    A.Waiting s g (frontier n n i j) (unspent n i j) :=
  A.untouched s g (frontier_ready hj hi) (fun _ r _ t h _ =>
    List.mem_append_right _ (remaining_mem.mpr ⟨r,after.trans_le h,t⟩))

theorem singleton (axis : Axis) (av : Ready n n a cs) (small : k ≤ 1)
    (v : (grid s).Cut a cs → ℂ) : A.carrier axis s av g v = v := by
  have e : g = 1 := by
    apply Equiv.ext
    intro t
    apply Fin.ext
    change (g t).val = t.val
    omega
  rw [e,(A.carrier_law axis s av).one]

end Slots
end Fourier.RectangleSchedule.UnitGrid
