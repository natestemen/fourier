import Fourier.OpenLanePartition

/-!
# Two word banks of physical inverse permutation entries

The data in each bank is the list of inverse permutation entries
in absolute coordinates relative to the active interval. Each entry
is present exactly once. The keys of the sorting passes use the old
sublists, and the two hit sublists are retained as spectators.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Together
variable {g : Geometry} {r q i j m k h : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

def rowList (p : Full g r q) (t : RowSlots g r) :=
  rowRank g t.1.val + image (p.1 t.1)⁻¹ t.2.val - g.right.card

def colList (p : Full g r q) (t : ColSlots g q) :=
  g.rank t.1.val + image (p.2 t.1)⁻¹ t.2.val - g.left.card

theorem rowList_bounds (p : Full g r q) (t : RowSlots g r) :
    g.right.card ≤ rowRank g t.1.val + image (p.1 t.1)⁻¹ t.2.val ∧
      rowList p t < rowRank g r - g.right.card := by
  have lo : g.right.card ≤ rowRank g t.1.val := rowRank_mono g (Nat.zero_le t.1.val)
  have hi : rowRank g t.1.val + image (p.1 t.1)⁻¹ t.2.val < rowRank g r :=
    lt_of_lt_of_le (Nat.add_lt_add_left (image_lt _ t.2.isLt) _) (rowRank_mono g t.1.isLt)
  unfold rowList
  omega

theorem colList_bounds (p : Full g r q) (t : ColSlots g q) :
    g.left.card ≤ g.rank t.1.val + image (p.2 t.1)⁻¹ t.2.val ∧ colList p t < g.rest q 0 := by
  have lo : g.left.card ≤ g.rank t.1.val := g.rank_mono (Nat.zero_le t.1.val)
  have hi : g.rank t.1.val + image (p.2 t.1)⁻¹ t.2.val < g.rank q :=
    lt_of_lt_of_le (Nat.add_lt_add_left (image_lt _ t.2.isLt) _) (g.rank_mono t.1.isLt)
  change _ ∧ _ < g.rank q - g.left.card
  unfold colList
  omega

theorem lists_injective {p z : Full g r q} (a : rowList p = rowList z) (b : colList p = colList z) :
    p = z := by
  apply Prod.ext
  · funext i
    apply inv_injective
    apply Equiv.ext
    intro t
    have lo := (rowList_bounds p ⟨i,t⟩).1
    have lz := (rowList_bounds z ⟨i,t⟩).1
    have eq := congrFun a ⟨i,t⟩
    simp only [rowList,image_at] at lo lz eq
    exact Fin.ext (by omega)
  · funext j
    apply inv_injective
    apply Equiv.ext
    intro t
    have lo := (colList_bounds p ⟨j,t⟩).1
    have lz := (colList_bounds z ⟨j,t⟩).1
    have eq := congrFun b ⟨j,t⟩
    simp only [colList,image_at] at lo lz eq
    exact Fin.ext (by omega)

abbrev count := Fintype.card (Hit x)
def cell : Fin (count x) ≃ Hit x := (Fintype.equivFin (Hit x)).symm

def packetRow (p : Full g r q) (t : Fin (count x)) := rowEnd x p (cell x t) - g.right.card
def packetCol (p : Full g r q) (t : Fin (count x)) := colEnd x p (cell x t) - g.left.card

theorem row_reindex (p : Full g r q) :
    rowList p ∘ rowLayout s x = Sum.elim (rowLocations x p) (packetRow x p ∘ (cell x).symm) := by
  funext u
  cases u with
  | inl _ => rfl
  | inr c => simp only [Function.comp_apply,Sum.elim_inr,packetRow,Equiv.apply_symm_apply];rfl

theorem col_reindex (p : Full g r q) :
    colList p ∘ colLayout s x = Sum.elim (colLocations x p) (packetCol x p ∘ (cell x).symm) := by
  funext u
  cases u with
  | inl _ => rfl
  | inr c => simp only [Function.comp_apply,Sum.elim_inr,packetCol,Equiv.apply_symm_apply];rfl

abbrev witnessBits (h : ℕ) := Transfer.bank h h + Transfer.bank h h

def incident (h : ℕ) (p : Full g r q) : Bits (witnessBits h) :=
  pair (Transfer.bits h h (Transfer.data h (packetRow x p)))
    (Transfer.bits h h (Transfer.data h (packetCol x p)))

abbrev tape (h : ℕ) := Transfer.wires h h + Transfer.wires h h + 0 + witnessBits h

def packet (h : ℕ) (p : Full g r q) : Bits (tape h) :=
  layout 0 (pair (Transfer.input h h (rowLocations x p) Fin.val)
    (Transfer.input h h (colLocations x p) Fin.val)) (incident x h p)

variable (cols : g.rest q 0 ≤ 2^h) (rs : g.rank q - g.right.card ≤ 2^h)

include s cols rs in
theorem packet_injective : Function.Injective (packet x h) := by
  intro p z eq
  have bank := congrArg (fun t : Bits (tape h) => t ∘ front _ 0 (witnessBits h)) eq
  simp only [packet,front_in] at bank
  obtain ⟨rbank,cbank⟩ := pair_inj bank
  have inc : incident x h p = incident x h z := by
    funext i
    exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))
  obtain ⟨ri,ci⟩ := pair_inj inc
  have hk := (oldSlot_fits s x (anyLive s x)).trans cols
  have hr := (oldRow_fits s x (anyLive s x)).trans rs
  have hc := (ends_fit s x (anyLive s x)).trans cols
  have br (p : Full g r q) (t : RowSlots g r) : rowList p t < 2^h := by
    have e := (rowList_bounds p t).2
    rw [terminal_rank s x] at e
    exact e.trans_le rs
  have bc (p : Full g r q) (t : ColSlots g q) := (colList_bounds p t).2.trans_le cols
  have rp : rowLocations x p = rowLocations x z :=
    (Transfer.input_inj hr (fun i => br p (rowLayout s x (.inl i)))
      (fun i => i.isLt.trans_le hr) (fun i => br z (rowLayout s x (.inl i)))
      (fun i => i.isLt.trans_le hr) rbank).1
  have cp : colLocations x p = colLocations x z :=
    (Transfer.input_inj hk (fun i => bc p (colLayout s x (.inl i)))
      (fun i => i.isLt.trans_le hk) (fun i => bc z (colLayout s x (.inl i)))
      (fun i => i.isLt.trans_le hk) cbank).1
  have rh : packetRow x p = packetRow x z :=
    Transfer.bits_inj hc (fun i => br p (rowLayout s x (.inr (cell x i))))
      (fun i => br z (rowLayout s x (.inr (cell x i)))) ri
  have ch : packetCol x p = packetCol x z :=
    Transfer.bits_inj hc (fun i => bc p (colLayout s x (.inr (cell x i))))
      (fun i => bc z (colLayout s x (.inr (cell x i)))) ci
  apply lists_injective
  · funext t
    obtain ⟨u,rfl⟩ := (rowLayout s x).surjective t
    exact congrFun (show rowList p ∘ rowLayout s x = rowList z ∘ rowLayout s x by
      rw [row_reindex,row_reindex,rh,rp]) u
  · funext t
    obtain ⟨u,rfl⟩ := (colLayout s x).surjective t
    exact congrFun (show colList p ∘ colLayout s x = colList z ∘ colLayout s x by
      rw [col_reindex,col_reindex,ch,cp]) u

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
