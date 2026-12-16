import Fourier.OpenThinWords

/-!
# Deterministic routing of the reduced thin mask

After stripping the common old endpoint, the routing assignment of a
thin rectangle is a single physical mask with amplitude one. The mask
is computed directly by the unique old/star insertion at each row and
the chronological splice of the resulting column masks.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Edge DiagramWindow InputStrip Young Young.SignedInduction UnitGrid Strip
variable {r q i j h k m n : ℕ} {g : Geometry}

private def forced (hit : h = k ∨ h = k+1) : Placement k h :=
  if e : h = k then e.symm ▸ Placement.plain else (hit.resolve_left e).symm ▸ Placement.star 0

private theorem forced_unique (hit : h = k ∨ h = k+1) (bound : h ≤ 1) (u : Placement k h) :
    u = forced hit := by
  rcases hit with rfl|rfl
  · cases u;simp [forced]
  · obtain rfl : k = 0 := by omega
    cases u
    simp [forced,Subsingleton.elim (α := Fin 1) _ 0]

private theorem forced_weight (hit : h = k ∨ h = k+1) (bound : h ≤ 1) (d : Orientation) :
    (forced hit).weight d = 1 := by
  rcases hit with rfl|rfl
  · simp [forced,Placement.weight]
  · obtain rfl : k = 0 := by omega
    simp [forced,Placement.weight]

variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)
  (thin : ∀ e, g.capacity e ≤ 1)

include s hj thin in
theorem active_small (hi : i < r) : x.active i ≤ 1 := by
  have h := (x.oldLink hi).2
  change (x.old (i+1)).card + pending Prod.fst i x.bits =
    (x.old i).card + g.capacity (row i) at h
  have e := x.oldLen hi
  rw [x.active_eq hi]
  obtain ⟨y,eq⟩ := column_continuation x s hj
  rw [width_pending x y eq hi] at h
  have := thin (row i)
  omega

include thin hj in
theorem widthOld_small : x.widthOld ≤ 1 := by
  have h := (x.liveLink hj).2
  have := thin (col j)
  unfold widthOld
  omega

def orderedRoute : (i : ℕ) → i ≤ r → GroupN (x.count i)
  | 0, _ => 1
  | i+1, hi => Placement.run (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi)
      (orderedRoute i (Nat.le_of_lt hi)) (forced (x.hit hi))

include s thin in
theorem route_deterministic (hi : i ≤ r) (F : GroupN (x.count i) → ℂ) :
    x.route hj 1 i hi F = F (x.orderedRoute hj i hi) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    have b := x.active_small s hj thin hi
    rw [route,placements,Law.push,Fintype.sum_eq_single (forced (x.hit hi))]
    · rw [forced_weight _ b,Complex.ofReal_one,one_mul,orderedRoute]
      exact ih (Nat.le_of_lt hi) _
    · intro u ne
      exact (ne (forced_unique _ b u)).elim

private theorem small_assignment (d : Orientation) (a b : Young.Cut.Mask m k) (bound : k ≤ 1) :
    Young.Cut.assignment d a b = if a = b then 1 else 0 := by
  rcases (show k = 0 ∨ k = 1 by omega) with rfl|rfl
  · have he : Young.Cut.rename ((Young.Cut.tailBand m 0).embed 1) a = a := by
      apply Young.Cut.base_injective
      rw [Young.Cut.base_rename (Young.Cut.tail_fixed _),map_one,mul_one]
    rw [Young.Cut.assignment,Fintype.sum_eq_single 1,he]
    · cases d <;> simp [Orientation.character]
    · intro p ne; exact (ne (Subsingleton.elim _ _)).elim
  · exact single_assignment _ _ _

def orderedMask : Young.Cut.Mask (x.old r).card (g.capacity (col j)) :=
  Young.Cut.readMask (x.length_eq s hj) (x.orderedRoute hj r le_rfl)

include thin in
theorem shuffle_delta :
    x.shuffle s hj (emptyMask _ _) = Pi.single (x.orderedMask s hj) 1 := by
  have iden : Stream.recast (x.widthOld_eq hj).symm
      (Young.Cut.base (emptyMask _ _)) = 1 := by
    apply image_inj
    funext t
    rw [image_recast,base_emptyMask,image_id,image_id]
  have unit : Law.root x.widthOld = 1 := by
    have h := x.widthOld_small hj thin
    rcases (show x.widthOld = 0 ∨ x.widthOld = 1 by omega) with e|e <;> simp [Law.root,e]
  funext b
  rw [shuffle,iden,unit,div_one,place,Law.mask,route_deterministic x s hj thin]
  simp only [small_assignment _ _ _ (thin (col j)),Pi.single_apply,orderedMask,
    apply_ite Complex.ofReal,Complex.ofReal_one,Complex.ofReal_zero,eq_comm]


private theorem rebase_delta (e : m = n) (a : Young.Cut.Mask m k) :
    rebase e (Pi.single a 1) = Pi.single (e ▸ a) 1 := by subst n;rfl

def fixedSlot : g.Slots j :=
  show Young.Cut.Mask (g.rank j) (g.capacity (col j)) from
    (x.rank_eq hj) ▸ x.orderedMask s hj

include thin in
theorem shuffleAt_delta {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live) :
    x.shuffleAt s hj ek er (emptyMask _ _) = Pi.single (x.fixedSlot s hj) 1 := by
  subst K R
  change rebase (x.rank_eq hj) (x.shuffle s hj (emptyMask _ _)) = _
  rw [shuffle_delta x s hj thin]
  exact rebase_delta _ _

end Fourier.RectangleSchedule.Geometry.ColumnStart

namespace Fourier.RectangleSchedule.Geometry.Inbound
open UnitGrid Edge

variable {r q i j : ℕ} {g : Geometry}
  (s : g.Opposite r q) (x : g.OpenInput r q) (thin : ∀ e, g.capacity e ≤ 1)

def plan : {j : ℕ} → g.Seam r q j → g.Pending q j
  | j, y =>
    if hj : j < q then
      g.joinMask hj (plan (following s hj y), (g.openSeam r hj y).fixedSlot s hj)
    else emptyMask _ _
termination_by j _ => q-j
decreasing_by omega

include thin in
theorem deterministic {j : ℕ} (hj : j ≤ q) (y : g.Seam r q j) (h : Fits x y) :
    scatter s x y h (emptyMask _ _) = Pi.single (plan s y) 1 := by
  funext b
  rcases hj.eq_or_lt with e|lt
  · subst j
    have he : b = plan s y := by
      have aux {m k : ℕ} (hk : k = 0) (u v : Young.Cut.Mask m k) : u = v := by
        subst k
        exact Subsingleton.elim (α := Unit) u v
      exact aux (g.rest_end q) _ _
    rw [scatter,dif_neg (lt_irrefl q),he,Pi.single_eq_same]
  obtain ⟨⟨c,d⟩,rfl⟩ := (g.joinMask lt).surjective b
  rw [← combine_empty x lt,scatter_step,atom]
  erw [ColumnStart.shuffleAt_delta _ _ _ thin (h.low lt) (h.high lt),
    deterministic (j := j+1) lt _ (h.next s lt)]
  conv_rhs => rw [plan,dif_pos lt]
  simp only [Pi.single_apply,Equiv.apply_eq_iff_eq,Prod.mk.injEq]
  split_ifs <;> simp_all
termination_by q-j
decreasing_by omega

def ticket : g.Pending q 0 := plan s (g.firstSeam r q x)

include thin in
theorem assignment_delta : (data s x).assign = Pi.single (ticket s x) 1 :=
  deterministic s x thin (Nat.zero_le q) _ (initialFits x)

end Fourier.RectangleSchedule.Geometry.Inbound
