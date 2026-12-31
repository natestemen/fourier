import Fourier.StaircaseExchangeSpine

/-!
# The common open-cell spectator label

Both directions release the same address by zeroing only the
current hit bit and the single moving vertex. The bit read on entry
is exactly the star occupation of the signed column window.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Spectators
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks CliffordT

variable {m c q : ℕ} (S : Sweep.Site m)

def erase (x : Bits (file m c q)) : Bits (file m c q) :=
  Fin.append (fun i : Fin (2*c*q) =>
    if i.val = S.todo.length then false else x (i.castAdd _))
    (Binary.fields fun i : Fin (2*c+q) => fun j : Fin (vertexSize m) =>
      if i.val = middle S+1 then false else
        x (Fin.natAdd (2*c*q) (finProdFinEquiv (i,j))))

private theorem clean {a : Frontier} {cs : List Cell} (x : S.geom.Cut a cs) (z : S.Live)
    (bits : ∀ i : Fin (2*c*q), (if i.val = S.todo.length then false
      else Sweep.Store.pending (2*c*q) x.bits i) = Sweep.Store.pending (2*c*q) z.val.val.bits i)
    (same : ∀ i, i ≠ middle S+1 → x.shape i = z.val.val.shape i) :
    erase S (record m c q x) = tags S c q z := by
  unfold erase tags cleared record spine
  refine congrArg₂ Fin.append (funext fun i => ?_) (congrArg Binary.fields (funext fun i => ?_))
  · rw [Fin.append_left];exact bits i
  · funext j
    rw [Fin.append_right,Binary.field_at]
    by_cases e : i.val = middle S+1
    · simp only [e,if_true]
    · simp only [if_neg e,same _ e]

private theorem empty_bit (z : S.Live) (i : Fin (2*c*q)) (e : i.val = S.todo.length) :
    Sweep.Store.pending (2*c*q) z.val.val.bits i = false := by
  have h : ¬ i.val < S.todo.reverse.length := by simp [e]
  rw [Sweep.Store.pending,dif_neg h]

abbrev orientation :=
  S.signs _ S.ready.fresh.1 _ S.ready.fresh.2.1

variable (z : S.Live)

theorem erase_first (i : (physicalTile z.val).Source) :
    erase S (record m c q (S.crossing.incoming ⟨z.val,i⟩)) = tags S c q z := by
  let x := S.crossing.incoming ⟨z.val,i⟩
  have eq : (expose S.ready.fresh.2.2 x.bits).2 = z.val.val.bits := by
    let k := middle S
    let h := S.geom.rowSize S.cell z.val.val.bits
    let Y := (DiagramWindow.signedIncoming z.val.property h i).val
    exact congrArg Prod.snd ((expose S.ready.fresh.2.2).apply_symm_apply
      (bit (z.val.val.shape k) Y h,z.val.val.bits))
  refine clean S x z (fun j => ?_) (fun j ne => Function.update_of_ne ne _ _)
  by_cases e : j.val = S.todo.length
  · rw [if_pos e,empty_bit S z j e]
  · rw [if_neg e,Sweep.Store.pending_cons S.ready.fresh.2.2,if_neg e,eq]

theorem erase_last (j : (physicalTile z.val).Target) :
    erase S (record m c q (S.crossing.outgoing ⟨z.val,j⟩)) = tags S c q z := by
  refine clean S _ z (fun i => ?_) (fun i ne => Function.update_of_ne ne _ _)
  by_cases e : i.val = S.todo.length
  · rw [if_pos e,empty_bit S z i e]
  · rw [if_neg e];rfl

theorem star (i : (physicalTile z.val).Source) (space : S.todo.length < 2*c*q) :
    record m c q (S.crossing.incoming ⟨z.val,i⟩)
      (Fin.castAdd _ (⟨S.todo.length,space⟩ : Fin (2*c*q))) = true ↔
      (DiagramWindow.nodes z.val.property).interlaced.star ∈ i.val.val := by
  rw [record,Fin.append_left,Sweep.Store.pending_cons S.ready.fresh.2.2,if_pos rfl]
  exact exposed_star (S.ready.swapAt S.step) (orientation S) S.ready.fresh.2.2 _ i

end Fourier.Staircase.Exchange.OpenRun.Spectators
