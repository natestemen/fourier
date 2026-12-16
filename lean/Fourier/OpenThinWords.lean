import Fourier.OpenSeparated

/-!
# The incoming skew coordinates of a thin open rectangle

Once the common inverse has been removed, each incoming chain is
literally the tableau with the specified old path. The proof includes
flat steps and an arbitrary nonempty initial fill, with coefficient +1.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Young Contents Young.StripSeed Young.SignedInduction DiagramWindow Edge UnitGrid EndSpace
variable {m n i j r q : ℕ} {g : Geometry} {B : Shape n} {F : ℕ → YoungDiagram}

/-- A literal reading of a skew path from an arbitrary initial fill. -/
def Reads (F : ℕ → YoungDiagram) (i : ℕ) (Q : Fill (F 0)) (Y : Tableau B) : Prop :=
  Extends Q Y ∧ ∀ j ≤ i, path Y (F j).card = F j

private theorem sizes (steps : ∀ j < i, Valid (g.sign (row j)) (F j) (F (j+1)))
    (a b : ℕ) (ab : a ≤ b) (bi : b ≤ i) : (F a).card ≤ (F b).card := by
  induction b,ab using Nat.le_induction with
  | base => rfl
  | succ b h ih => exact (ih (by omega)).trans (size_le (steps b bi).le)

private theorem path_take (P : Tableau B) (le : m ≤ n) (e : j ≤ m) :
    path (take P le).2 j = path P j := by
  rw [path_at _ e,path_at _ (e.trans le),RowPath.take_take _ _ le]

private theorem old_read (steps : ∀ j < i, Valid (g.sign (row j)) (F j) (F (j+1)))
    (tip : B.val = F i) (Y : Tableau B)
    (nz : g.rowWave F i Y ≠ 0) : ∀ j ≤ i, path Y (F j).card = F j := by
  induction i generalizing n with
  | zero =>
    intro j hj
    obtain rfl : j = 0 := by omega
    rw [← tip,B.property,path_full]
  | succ i ih =>
    intro j hj
    rcases hj.eq_or_lt with e|lt
    · rw [e,← tip,B.property,path_full]
    have le : (F i).card ≤ n := (size_le (steps _ (Nat.lt_succ_self i)).le).trans_eq
      ((congrArg YoungDiagram.card tip.symm).trans B.property)
    rw [rowWave,if_pos tip,dif_pos le] at nz
    have p : g.rowWave F i (take Y le).2 ≠ 0 := left_ne_zero_of_mul nz
    have top : (take Y le).1.val = F i :=
      of_not_not fun e => p (rowWave_other _ _ _ _ e)
    rw [← path_take _ le (sizes steps _ i (by omega) (by omega))]
    exact ih (fun _ h => steps _ (by omega)) top _ p j (by omega)

private theorem old_literal (steps : ∀ j < i, Valid (g.sign (row j)) (F j) (F (j+1)))
    (small : ∀ j < i, (F (j+1)).card ≤ (F j).card+1) (tip : B.val = F i)
    (Y : Tableau B) (trace : ∀ j ≤ i, path Y (F j).card = F j) : g.rowWave F i Y = 1 := by
  induction i generalizing n with
  | zero => rw [rowWave,if_pos tip]
  | succ i ih =>
    have le : (F i).card ≤ n := (size_le (steps _ (Nat.lt_succ_self i)).le).trans_eq
      ((congrArg YoungDiagram.card tip.symm).trans B.property)
    have top : (take Y le).1.val = F i := (path_at Y le).symm.trans (trace i (by omega))
    have valid : Valid (g.sign (row i)) (take Y le).1.val B.val := by
      rw [top,tip];exact steps _ (by omega)
    have ih' := ih (fun _ h => steps _ (by omega)) (fun _ h => small _ (by omega)) top
      (take Y le).2 (fun j hj => (path_take _ le (sizes steps j i hj (by omega))).trans
        (trace j (by omega)))
    have len := (Nat.add_sub_of_le le).symm
    have sh : n - (F i).card ≤ 1 := by
      have he := (congrArg YoungDiagram.card tip.symm).trans B.property
      have := small i (by omega)
      omega
    rw [rowWave,if_pos tip,dif_pos le]
    dsimp only
    rw [ih',rowAtom_eq _ _ valid len,small_vector valid len sh _ _,if_pos (take_extends Y le),
      Complex.ofReal_one,one_mul]

theorem old_delta (steps : ∀ j < i, Valid (g.sign (row j)) (F j) (F (j+1)))
    (small : ∀ j < i, (F (j+1)).card ≤ (F j).card+1) (tip : B.val = F i)
    (Q : Fill (F 0)) (Y : Tableau B) :
    g.chainAmp F i (singleRoot Q) Y = if Reads F i Q Y then 1 else 0 := by
  have le := (sizes steps 0 i (Nat.zero_le _) le_rfl).trans_eq
    ((congrArg YoungDiagram.card tip.symm).trans B.property)
  rw [chainAmp]
  split
  · rename_i read
    rw [old_literal steps small tip Y read.2,origin_eq _ _ le,take_eq _ _ _ read.1,
      singleRoot_eq,if_pos rfl,one_mul]
  · rename_i no
    exact of_not_not fun nz => no ⟨Slice.old_prefix Y le (right_ne_zero_of_mul nz),
      old_read steps tip Y (left_ne_zero_of_mul nz)⟩


theorem unique_read (steps : ∀ j < i, Valid (g.sign (row j)) (F j) (F (j+1)))
    (small : ∀ j < i, (F (j+1)).card ≤ (F j).card+1) (tip : B.val = F i)
    (Q : Fill (F 0)) : ∃! P : Tableau B, Reads F i Q P := by
  have norm := chain_inner (singleRoot Q) (singleRoot Q) steps tip
  rw [rootDot_single,if_pos rfl] at norm
  let f : Tableau B → ℂ := g.chainAmp F i (singleRoot Q)
  have one (Y : Tableau B) : f Y = 1 ↔ Reads F i Q Y := by
    rw [show f Y = _ from old_delta steps small tip Q Y]
    simp
  obtain ⟨Y,_,nz⟩ := Finset.exists_ne_zero_of_sum_ne_zero (norm.trans_ne one_ne_zero)
  have read : Reads F i Q Y := of_not_not fun e =>
    right_ne_zero_of_mul nz ((old_delta steps small tip Q Y).trans (if_neg e))
  refine ⟨Y,read,fun Z hz => ?_⟩
  have eq := (one Z).mpr hz
  rw [unit_hit f Y norm ((one Y).mpr read),Pi.single_apply] at eq
  split at eq
  · assumption
  · exact (zero_ne_one eq).elim

variable (x : g.OpenInput r q) (thin : ∀ e, g.capacity e ≤ 1)

include thin in
theorem row_small (hi : i < r) :
    (inputRows x (i+1)).card ≤ (inputRows x i).card + 1 := by
  let y := g.firstSeam r q x
  have h := (y.link _ _ (seam_row q 0 hi)).2
  rw [show r-(i+1)+0+1 = r-i by omega] at h
  have e : y.shape = x.shape := transport_shapes _ _ _
  rw [e] at h
  have := thin (row i)
  simp only [Nat.add_zero] at h
  unfold inputRows
  omega

include thin in
theorem col_small (hi : i < q) :
    (chain x (i+1)).card ≤ (chain x i).card + 1 := by
  have h : (initial r q)[r+i]? = some (col i) := by
    rw [initial,List.getElem?_append_right (by simp [rows])]
    simp [rows,cols,hi]
  have he := (x.link _ _ h).2
  have := thin (col i)
  simp only [Nat.add_assoc] at he
  unfold chain
  omega

def rowWord (Q : Fill (chain x 0)) : Fill g.left :=
  Classical.choose (unique_read (B := ⟨g.left,rfl⟩) (fun _ h => row_valid x h)
    (fun _ h => row_small x thin h) (row_top x).symm Q).exists

def colWord (Q : Fill (chain x 0)) : Fill g.right :=
  Classical.choose (unique_read (B := ⟨g.right,rfl⟩) (g := g.byColumn)
    (fun _ h => valid x h) (fun _ h => col_small x thin h) (final x).symm Q).exists

theorem read_rows (Q : Fill (chain x 0)) : Reads (inputRows x) r Q (rowWord x thin Q) :=
  Classical.choose_spec (unique_read (B := ⟨g.left,rfl⟩) (fun _ h => row_valid x h)
    (fun _ h => row_small x thin h) (row_top x).symm Q).exists

theorem read_cols (Q : Fill (chain x 0)) : Reads (chain x) q Q (colWord x thin Q) :=
  Classical.choose_spec (unique_read (B := ⟨g.right,rfl⟩) (g := g.byColumn)
    (fun _ h => valid x h) (fun _ h => col_small x thin h) (final x).symm Q).exists

theorem rows_delta (Q : Fill (chain x 0)) (s : g.Opposite r q) :
    (data s x).rows Q = Pi.single (rowWord x thin Q) 1 := by
  have h := chain_inner (B := ⟨g.left,rfl⟩) (g := g) (F := inputRows x) (i := r)
    (singleRoot Q) (singleRoot Q) (fun _ h => row_valid x h) (row_top x).symm
  rw [show inputRows x 0 = chain x 0 from rfl,rootDot_single,if_pos rfl] at h
  have one : rowState x Q (rowWord x thin Q) = 1 :=
    (old_delta (fun _ h => row_valid x h) (fun _ h => row_small x thin h)
      (row_top x).symm Q _).trans (if_pos (read_rows x thin Q))
  have he : (data s x).rows Q = rowState x Q :=
    funext fun _ => (rowState_eq _ _ _).symm
  rw [he]
  exact unit_hit _ _ h one

theorem cols_delta (Q : Fill (chain x 0)) (s : g.Opposite r q) :
    (data s x).col Q = Pi.single (colWord x thin Q) 1 := by
  refine unit_hit _ _ (column_norm x Q) ?_
  exact (old_delta (B := ⟨g.right,rfl⟩) (g := g.byColumn)
    (fun _ h => valid x h) (fun _ h => col_small x thin h)
    (final x).symm Q _).trans (if_pos (read_cols x thin Q))

end Fourier.RectangleSchedule.Geometry.Inbound
