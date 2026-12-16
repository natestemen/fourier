import Fourier.PrimaryToll

/-!
# Pointwise raw-mask motion at the incoming seam

The matching law moves with the table. Every source mask gives the
same physical active plan, the same destination table, and the same
column parity. All casts are witnessed by equality of position maps.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.Cut Young.Cut.Panel
variable {m n k l : ℕ}

def changeMask (e : m = n) (h : k = l) : Mask m k ≃ Mask n l := by
  subst n l;exact Equiv.refl _

theorem change_wire (e : m = n) (h : k = l) (b : Mask m k) :
    wire (changeMask e h b) = wire b := by subst n l;rfl

theorem change_prior (e : m = n) (h : k = l) (b : Mask m k) (i : ℕ) :
    prior (slot (changeMask e h b)) i = prior (slot b) i := by subst n l;rfl

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.Inbound
open UnitGrid Young Young.Cut Young.Cut.Panel Edge
variable {g h : Geometry} {r q : ℕ} {Z : Plan r}
  (s : g.Opposite r q) (t : h.Opposite r q)
  (x : g.OpenInput r q) (y : h.OpenInput r q)

theorem initial_bit {i j : ℕ} (hi : i < r) (hj : j < q) :
    booked (g.firstSeam r q x).bits (i,j) = booked x.bits (i,j) := by
  have a : (i,j) ∈ cells r q := mem_cells.mpr ⟨hi,hj⟩
  have b : (i,j) ∈ remainingColumns r q 0 :=
    List.mem_flatMap.mpr ⟨j,by simp [hj],mem_column.mpr ⟨hi,rfl⟩⟩
  rw [booked,booked,dif_pos b,dif_pos a,firstSeam,transport_bits]

def charge (Z : Plan r) :=
  if Transit Z x.bits y.bits 0 q then hitPhase Z x.bits 0 q else (0 : ℂ)

theorem charge_conj (Z : Plan r) : conj (charge x y Z) = charge x y Z := by
  unfold charge
  split <;> simp [hitPhase]

theorem first_charge (e : Exchanged g h Z q) :
    toll s t Z (g.firstSeam r q x) (h.firstSeam r q y) = charge x y Z := by
  have same : Transit Z (g.firstSeam r q x).bits (h.firstSeam r q y).bits 0 q ↔
      Transit Z x.bits y.bits 0 q := by
    unfold Transit
    refine forall_congr' fun j => forall_congr' fun _ => forall_congr' fun hj =>
      forall_congr' fun i => ?_
    rw [initial_bit x i.isLt hj,initial_bit y (Z.perm i).isLt hj]
  rw [toll_eq s t e (Nat.zero_le q),charge,if_congr same rfl rfl]
  split
  · unfold hitPhase
    apply congrArg ((-1 : ℂ)^·)
    refine Finset.sum_congr rfl fun j hj => ?_
    have h {a b : ℕ} (hi : b ≤ r) :
        (∑ i ∈ Finset.Ico a b, booked (g.firstSeam r q x).bits (i,j)) =
          ∑ i ∈ Finset.Ico a b, booked x.bits (i,j) := Finset.sum_congr rfl fun i h =>
      initial_bit x ((Finset.mem_Ico.mp h).2.trans_le hi) (Finset.mem_Ico.mp hj).2
    exact congrArg₂ (· * ·) (h (Z.bc.trans Z.fit)) (h Z.fit)
  · rfl

variable (e : Exchanged g h Z q) {P : Plan (h.left.card+h.rest q 0)}
    (plan : RowPlan g Z P)

def imageMask (e : Exchanged g h Z q) :=
  changeMask e.initial.symm e.rest_eq.symm

include plan in
theorem ranks_at (b : g.Pending q 0) (nz : raw s x b ≠ 0) :
    image (P.onList (slot (imageMask e b))).perm =
      image ((g.firstSeam r q x).bands.physical Z).perm := by
  have one {i : ℕ} (hi : i ≤ r) :
      prior (slot (imageMask e b)) (rowRank g i) = (g.firstSeam r q x).bands.cut i := by
    rw [imageMask,change_prior]
    exact future_prior s _ _ hi b nz
  apply same_image
  · simp only [Plan.onList,plan.a];exact one (Z.ab.trans (Z.bc.trans Z.fit))
  · simp only [Plan.onList,plan.b];exact one (Z.bc.trans Z.fit)
  · simp only [Plan.onList,plan.c];exact one Z.fit

variable (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
  (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)

include plan hs ht vs vt in
theorem raw_move (b : g.Pending q 0) (nz : raw s x b ≠ 0) :
    raw t y (move P.perm (imageMask e b)) = charge x y Z * raw s x b := by
  obtain ⟨c,hc,amp⟩ := future_move s t e plan hs ht vs vt (Nat.zero_le q)
    (g.firstSeam r q x) (h.firstSeam r q y) b nz
  have motion : Motion P ((g.firstSeam r q x).bands.physical Z) b
      (move P.perm (imageMask e b)) := by
    intro i
    rw [← ranks_at s x e plan b nz,← Plan.rank_action,wire_motion,imageMask,change_wire]
    rfl
  erw [motion.unique hc,← first_charge s t x y e]
  exact amp

end Fourier.RectangleSchedule.Geometry.Inbound
