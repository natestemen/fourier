import Fourier.ColumnTrace
import Fourier.FrontierUnitary

/-!
# Unitarity, closed seams and uniqueness for one column

A column preserves the complex inner product on the full promised
space. For a fixed input, the emitted shapes determine the only
possible output with the same spectators. With an empty right
endpoint, every untouched upward strip is already empty.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.RectangleSchedule

open Edge DiagramWindow
variable {r q j : ℕ} {a b : Frontier} {cs ds : List Cell}

theorem Segment.surjective {L : Bases} (z : Splits r q L) (p : Segment r q ds a cs b) :
    Function.Surjective (p.product (compressed z)) := by
  induction p with
  | nil => exact Function.surjective_id
  | cons av adj p ih =>
    intro y
    obtain ⟨x,rfl⟩ := ih y
    exact ⟨(z av adj).back x,congrArg (p.product (compressed z)) ((z av adj).right_inverse x)⟩

theorem Split.isometry {I O : Type} [Fintype I] [Fintype O]
    (z : Split I O) [Fintype z.Sector] (x y : I → ℂ) :
    (∑ t, conj (z.layer x t) * z.layer y t) = ∑ i, conj (x i) * y i := by
  rw [z.adjoint_sum,z.left_inverse]

namespace Geometry
variable {g : Geometry} (signs : g.Opposite r q) (hj : j < q)

theorem segment_unitary (p : Segment r q ds a cs b) (x y : g.Cut a (cs ++ ds) → ℂ) :
    (∑ t, conj (p.product (compressed (splits signs)) x t) *
      p.product (compressed (splits signs)) y t) = ∑ i, conj (x i) * y i := by
  induction p with
  | nil => rfl
  | @cons a b d c cs av adj p ih =>
    let z : Split (g.Cut a ((c::cs) ++ ds)) (g.Cut b (cs ++ ds)) := splits signs av adj
    letI : Fintype z.Sector := sectorFintype signs av adj
    change (∑ t, conj (p.product (compressed (splits signs)) (z.layer x) t) *
      p.product (compressed (splits signs)) (z.layer y) t) = _
    rw [ih]
    exact Split.isometry z x y

theorem columnMap_unitary (x y : g.ColumnStart r q j → ℂ) :
    (∑ t, conj (columnMap signs hj x t) * columnMap signs hj y t) =
      ∑ i, conj (x i) * y i :=
  segment_unitary signs (crossing r hj) x y

theorem columnMap_columns (x y : g.ColumnStart r q j) :
    (∑ t, conj (columnMap signs hj (Pi.single x 1) t) *
      columnMap signs hj (Pi.single y 1) t) = if x = y then 1 else 0 := by
  rw [columnMap_unitary, Fintype.sum_eq_single x]
  · simp [Pi.single_apply]
  · intro i hi
    simp [hi]

theorem columnMap_norm (x : g.ColumnStart r q j) :
    (∑ t, conj (columnMap signs hj (Pi.single x 1) t) *
      columnMap signs hj (Pi.single x 1) t) = 1 := by
  rw [columnMap_columns,if_pos rfl]

theorem columnMap_surjective : Function.Surjective (columnMap signs hj) :=
  (crossing r hj).surjective (splits signs)

variable {x : g.ColumnStart r q j} {y z : g.ColumnEnd r q j}

theorem column_support (h : columnMap signs hj (Pi.single x 1) y ≠ 0) :
    Unchanged r (column r j) x y := by
  rw [column_entry] at h
  exact of_not_not fun e => h (if_neg e)

theorem Unchanged.ext_emitted (ey : Unchanged r (column r j) x y)
    (ez : Unchanged r (column r j) x z) (h : ∀ i ≤ r, y.emitted i = z.emitted i) :
    y = z := by
  apply Cut.ext (funext fun u => (ey.bits u).symm.trans (ez.bits u))
  funext i
  by_cases hi : i ≤ j ∨ r+j < i
  · exact (((unchanged_column x y).mp ey).2 i hi).symm.trans
      (((unchanged_column x z).mp ez).2 i hi)
  · have eq := h (r+j+1-i) (by omega)
    rwa [ColumnEnd.emitted,ColumnEnd.emitted,show r-(r+j+1-i)+j+1 = i by omega] at eq

theorem ColumnStart.Reads.unique {B : Contents.Shape (x.count r)} {Y : Contents.Tableau B}
    (ey : Unchanged r (column r j) x y) (ez : Unchanged r (column r j) x z)
    (ry : x.Reads y Y) (rz : x.Reads z Y) : y = z :=
  ey.ext_emitted ez (fun i hi => (ry i hi).symm.trans (rz i hi))

theorem seam_empty (w : g.Cut (seam r q j) cs) (empty : g.right = ⊥)
    (i : ℕ) (hi : r+j ≤ i) : w.shape i = ⊥ := by
  suffices aux : ∀ n k, r+j ≤ k → (seam r q j).length ≤ k+n → w.shape k = ⊥ from
    aux (seam r q j).length i hi (by omega)
  intro n
  induction n with
  | zero =>
    intro k _ h
    exact (w.finish k h).trans empty
  | succ n ih =>
    intro k hk len
    by_cases e : (seam r q j).length ≤ k
    · exact (w.finish k e).trans empty
    have e' : k < (seam r q j).length := by omega
    have pos : (cols j ++ rows r).length ≤ k := by simp [rows,cols];omega
    have up : ∃ u, (seam r q j)[k]? = some (col u) := by
      rw [seam,List.getElem?_append_right pos]
      have lt : k - (cols j ++ rows r).length < (List.range' j (q-j)).length := by
        rw [seam,List.length_append,List.length_map] at e'
        omega
      rw [List.getElem?_map,List.getElem?_eq_getElem lt]
      exact ⟨_,rfl⟩
    obtain ⟨u,hu⟩ := up
    exact le_bot_iff.mp ((w.link k _ hu).1.le.trans_eq (ih (k+1) (by omega) (by omega)))

theorem ColumnStart.old_empty (x : g.ColumnStart r q j) (empty : g.right = ⊥) :
    x.old 0 = ⊥ := seam_empty x empty (r+j) le_rfl

theorem ColumnStart.live_empty (x : g.ColumnStart r q j) (empty : g.right = ⊥) :
    x.live = ⊥ := seam_empty x empty (r+j+1) (by omega)

theorem ColumnStart.fully_matched (x : g.ColumnStart r q j) (empty : g.right = ⊥)
    (hj : j < q) : pending Prod.snd j x.bits = g.capacity (col j) := by
  have eq := (x.liveLink hj).2
  rw [x.live_empty empty,x.old_empty empty] at eq
  exact Nat.add_left_cancel eq

end Geometry
end Fourier.RectangleSchedule
