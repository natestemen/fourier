import Fourier.SliceStep

/-!
# Restricting the full circuit at a fixed exterior assignment

The compressed geometry here has individual capacities zero or one.
It keeps the actual small table, including empty positions. Every
coefficient in its transfer agrees with the global circuit with the
same exterior, and no other exterior contributes to the answer.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice.Place
open Edge Geometry Strip Arbitrary
variable {n r q : ℕ} {a b : Frontier} {cs : List Cell} {c : Cell}
    {s : Orientation} (P : Place n r q) (Y : P.Exit s) (v : P.Valid)

theorem stage_restrict (av : Ready r q a (c::cs)) (adj : Adjacent r c a b)
    (nd : (P.frame a).Nodup) (fr : P.cell c ∉ P.table cs)
    (w : Space s (P.frame a) (P.table (c::cs))) :
    stage s (P.lift_adj av.fresh.1 adj) nd fr w ∘ P.put Y v (av.advance adj) =
      (splits (P.signs Y) av adj).layer (w ∘ P.put Y v av) := by
  let Z := splits (P.signs Y) av adj
  letI : Fintype Z.Sector := sectorFintype (P.signs Y) av adj
  let A := stage s (P.lift_adj av.fresh.1 adj) nd fr
  funext y
  exact restrict Z.layer A.toLinearMap _ (P.put_injective Y v av)
    Z.isometry (fun w => ⟨Z.back w,Z.right_inverse _⟩)
    (stage_unitary s _ nd fr) A.surjective y (P.put Y v (av.advance adj) y)
    (fun x => P.face_matrix Y v av (av.advance adj) x y adj nd fr) w

theorem path_restrict (p : Path r q a cs b) (av : Ready r q a cs) (bv : Ready r q b [])
    (w : Space s (P.frame a) (P.table cs)) :
    circuit s (P.lift_path p) (P.distinct v av).1 (ds := P.tail) (P.distinct v av).2 w ∘
        P.put Y v bv =
      p.product (compressed (splits (P.signs Y))) (w ∘ P.put Y v av) := by
  induction p with
  | nil =>
    change circuit s (n := n) (.nil _) _ (ds := P.tail) _ w ∘ _ = _
    rw [circuit_nil]
    rfl
  | @cons a b d c cs h u p ih =>
    have nd := (P.distinct v h).1
    have fr := (P.fresh (P.distinct v h).2).1
    change circuit s (.cons (P.lift_adj h.fresh.1 u) (P.lift_path p)) nd
      (ds := P.tail) _ w ∘ _ = _
    rw [circuit_cons s (P.lift_adj h.fresh.1 u) (P.lift_path p),Path.product,LinearMap.comp_apply]
    exact (ih (h.advance u) bv _).trans (congrArg (p.product _)
      (P.stage_restrict Y v h u nd fr w))

theorem transfer_at (w : Space s (P.frame (initial r q)) (P.table (cells r q))) :
    circuit s (P.lift_path (schedule r q)) v.1 (ds := P.tail) v.2 w Y =
      Geometry.rectangle (P.signs Y) (w ∘ P.put Y v (ready_initial r q)) (P.innerEnd Y) := by
  have h := congrFun (P.path_restrict Y v (schedule r q) (ready_initial r q)
    (end_ready r q) w) (P.innerEnd Y)
  rw [Function.comp_apply,P.fill_end] at h
  exact h

end Fourier.RectangleSchedule.UnitGrid.Slice.Place
