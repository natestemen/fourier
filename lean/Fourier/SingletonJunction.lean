import Fourier.SingletonOutside

/-!
# Arbitrary exterior walks through the intersection of two frontiers

Undo the cells below a common band and process the additional ones above
it. The two cell lists need not be in column-major order. They are
ordinary geometric routes from their intersection, with the true pending
table reindexed between the two walks. No operator identities are part
of the route data.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Edge Young Strip BandKernel BandKernel.Transport

variable {n j : ℕ} {s : Orientation}

def straightEquiv (s : Orientation) (hj : j ≤ n) :
    (GroupN (Total s n j) → ℂ) ≃ₗ[ℂ] (State s n j → ℂ) :=
  (Young.Cut.front _ _).trans {
    toFun := fun v X => v (mask hj X) (word X)
    invFun := fun v a l => v ((coordinates s hj).symm (a,l))
    left_inv := by
      intro v
      funext a l
      exact congrArg (fun z : Raw s n j => v z.1 z.2) ((coordinates s hj).apply_symm_apply (a,l))
    right_inv := fun v => funext fun X => congrArg v ((coordinates s hj).symm_apply_apply X)
    map_add' := fun _ _ => rfl
    map_smul' := fun _ _ => rfl }

theorem straight_eq (s : Orientation) (hj : j ≤ n) (v : GroupN (Total s n j) → ℂ) :
    straightEquiv s hj v = partialTransform s hj v :=
  funext fun X => (partial_at hj v X).symm

theorem straight_unitary (s : Orientation) (hj : j ≤ n) (v w : GroupN (Total s n j) → ℂ) :
    (∑ X, conj (straightEquiv s hj v X) * straightEquiv s hj w X) = ∑ u, conj (v u) * w u := by
  rw [straight_eq,straight_eq,← encoded_parseval (signs s n) rfl rfl hj,encoded_front,
    encoded_front,Young.Cut.front_parseval]

/-- The lower and upper lists are the two differences of the ideals.
The untouched list is their common pending table. -/
structure Junction (n j : ℕ) where
  fit : j ≤ n
  common : Frontier
  target : Frontier
  lower : List Cell
  upper : List Cell
  keep : List Cell
  lowerPath : Route n common lower (seam n n j)
  upperPath : Route n common upper target
  split : (remainingColumns n n j).Perm (upper ++ keep)
  fresh : (lower ++ (upper ++ keep)).Nodup

namespace Junction
variable (J : Junction n j)

def Fits (B : RowBand s n j) : Prop :=
  (∀ c ∈ J.lower, B.b ≤ c.1 ∧ c.2 < j) ∧ (∀ c ∈ J.upper, c.1 < B.a ∧ j ≤ c.2)

theorem lower_away {B : RowBand s n j} (h : J.Fits B) (c : Cell) (hc : c ∈ J.lower) :
    B.kernel.Away c (vertex n c) := by
  obtain ⟨a,b⟩ := h.1 c hc
  exact ⟨image_fixed B.support (Or.inr a),Or.inl (show n-c.1+c.2 < n-B.b+j by omega)⟩

theorem upper_away {B : RowBand s n j} (h : J.Fits B) (c : Cell) (hc : c ∈ J.upper) :
    B.kernel.Away c (vertex n c) := by
  obtain ⟨a,b⟩ := h.2 c hc
  have := B.valid
  have := B.fit
  exact ⟨image_fixed B.support (Or.inl a),Or.inr (show n-B.a+j < n-c.1+c.2 by omega)⟩

theorem same_edge {a b : Frontier} {cs : List Cell} (p : Route n a cs b) (t : ℕ)
    (h : ∀ c ∈ cs, t+1 ≠ vertex n c ∧ t ≠ vertex n c) : a[t]? = b[t]? := by
  induction p with
  | nil => rfl
  | cons adj _ ih =>
    obtain ⟨l,r⟩ := h _ List.mem_cons_self
    exact (adj.spectator l r).trans (ih (fun _ hx => h _ (List.mem_cons_of_mem _ hx)))

theorem reach {B : RowBand s n j} (h : J.Fits B) {i : ℕ} (lo : B.a ≤ i) (hi : i < B.b) :
    J.target[n-(i+1)+j]? = some (row i) := by
  have lt := hi.trans_le B.fit
  have up := same_edge J.upperPath (n-(i+1)+j) (by
    intro c hc
    obtain ⟨x,y⟩ := h.2 c hc
    unfold vertex
    omega)
  have low := same_edge J.lowerPath (n-(i+1)+j) (by
    intro c hc
    obtain ⟨x,y⟩ := h.1 c hc
    unfold vertex
    omega)
  exact up.symm.trans (low.trans (seam_row n j lt))

theorem swapLists : (J.lower ++ (J.upper ++ J.keep)).Perm (J.upper ++ (J.lower ++ J.keep)) :=
  List.perm_append_comm_assoc _ _ _

theorem nodup : J.common.Nodup :=
  J.lowerPath.perm.nodup_iff.mpr (seam_ready n J.fit).nodup

def backPath : Walk n (J.upper ++ J.keep) J.common J.lower (seam n n j) :=
  Classical.choice (walk J.lowerPath J.nodup J.fresh)

def nextPath : Walk n (J.lower ++ J.keep) J.common J.upper J.target :=
  Classical.choice (walk J.upperPath J.nodup (J.swapLists.nodup_iff.mp J.fresh))

abbrev Output (s : Orientation) := (grid s).Cut J.target (J.lower ++ J.keep)

/-- The physical circuit is fixed independently of the permutation or
band being acted on. It consists of actual swaps and wire renamings. -/
def relocate (s : Orientation) : (State s n j → ℂ) ≃ₗ[ℂ] (J.Output s → ℂ) :=
  (((renameSpace (orderEquiv (grid s) (seam n n j) J.split)).trans
      (walkMap s J.backPath).symm).trans
        (renameSpace (orderEquiv (grid s) J.common J.swapLists))).trans (walkMap s J.nextPath)

def transport {B : RowBand s n j} (h : J.Fits B) :
    B.kernel.Transport (grid s) (seam n n j) (remainingColumns n n j)
      J.target (J.lower ++ J.keep) :=
  (((reorder B.kernel (grid s) _ J.split).trans
      (along s J.backPath (J.lower_away h)).symm).trans
        (reorder B.kernel (grid s) _ J.swapLists)).trans (along s J.nextPath (J.upper_away h))

theorem transport_eq {B : RowBand s n j} (h : J.Fits B) :
    (J.transport h).map = J.relocate s := by
  simp only [transport,Transport.trans,Transport.symm,along_eq]
  rfl

def transform (s : Orientation) :
    (GroupN (Total s n j) → ℂ) ≃ₗ[ℂ] (J.Output s → ℂ) :=
  (straightEquiv s J.fit).trans (J.relocate s)

theorem unitary {B : RowBand s n j} (h : J.Fits B) (v w : GroupN (Total s n j) → ℂ) :
    (∑ Y, conj (J.transform s v Y) * J.transform s w Y) = ∑ u, conj (v u) * w u := by
  simp only [transform,LinearEquiv.trans_apply,← J.transport_eq h]
  rw [Transport.unitary,straight_unitary]

theorem intertwine {B : RowBand s n j} (h : J.Fits B) (v : GroupN (Total s n j) → ℂ) :
    B.kernel.act (J.transform s v) = J.transform s (fun u => v (B.p⁻¹ * u)) := by
  simp only [transform,LinearEquiv.trans_apply,← J.transport_eq h,straight_eq]
  rw [← Transport.commutes,B.kernel_intertwine]

theorem conjugate {B : RowBand s n j} (h : J.Fits B) (w : J.Output s → ℂ) :
    B.kernel.act w = J.transform s (fun u => (J.transform s).symm w (B.p⁻¹ * u)) := by
  have e := J.intertwine h ((J.transform s).symm w)
  rw [LinearEquiv.apply_symm_apply] at e
  exact e

end Junction

namespace RowBand

def compose (B C : RowBand s n j) : RowBand s n j where
  a := min B.a C.a
  b := max B.b C.b
  valid := (min_le_left _ _).trans (B.valid.trans (le_max_left _ _))
  fit := max_le B.fit C.fit
  reach := B.reach
  p := B.p * C.p
  support := by
    intro i hi
    rw [Equiv.Perm.mul_apply,C.support i (by omega),B.support i (by omega)]

def inverse (B : RowBand s n j) : RowBand s n j :=
  { B with p := B.p⁻¹, support := B.support.inverse }

end RowBand

namespace Junction
variable (J : Junction n j) {B C : RowBand s n j}

theorem fits_compose (h : J.Fits B) (k : J.Fits C) : J.Fits (B.compose C) :=
  ⟨fun c hc => ⟨max_le (h.1 c hc).1 (k.1 c hc).1,(h.1 c hc).2⟩,
    fun c hc => ⟨lt_min (h.2 c hc).1 (k.2 c hc).1,(h.2 c hc).2⟩⟩

/-- Both operations may have distinct supports inside the common reach.
Their product acts on the interval hull of the two supports. -/
theorem composition (h : J.Fits B) (k : J.Fits C) (w : J.Output s → ℂ) :
    (B.compose C).kernel.act w = B.kernel.act (C.kernel.act w) := by
  obtain ⟨v,rfl⟩ := (J.transform s).surjective w
  rw [J.intertwine (J.fits_compose h k),J.intertwine k,J.intertwine h]
  simp only [RowBand.compose,mul_inv_rev,mul_assoc]

theorem cancellation (h : J.Fits B) (w : J.Output s → ℂ) :
    B.inverse.kernel.act (B.kernel.act w) = w := by
  obtain ⟨v,rfl⟩ := (J.transform s).surjective w
  rw [J.intertwine h,J.intertwine (B := B.inverse) h]
  simp only [RowBand.inverse,inv_inv,inv_mul_cancel_left]

end Junction
end Fourier.RectangleSchedule.UnitGrid
