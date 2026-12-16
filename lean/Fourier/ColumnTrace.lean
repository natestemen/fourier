import Fourier.ColumnEntry

/-!
# From geometric columns to tableau prefixes

The old path and booked bits alone determine the chronological row
strips, their active widths and all tableau prefix lengths. Reading
the new path from a tableau then gives exactly the same list of faces
as the geometric column. This connects the two sweeps without an
assumption identifying their operators.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule

open Edge DiagramWindow Contents Young.StripSeed Young.SignedInduction

variable {r q j i : ℕ} {a b : Frontier} {cs ds : List RectangleSchedule.Cell}

theorem Segment.injective {L : Bases} (z : Splits r q L) (p : Segment r q ds a cs b) :
    Function.Injective (p.product (compressed z)) := by
  induction p with
  | nil => exact Function.injective_id
  | cons av adj p ih =>
    intro x y h
    exact (Function.LeftInverse.injective (f := (z av adj).layer)
      (g := (z av adj).back) ((z av adj).left_inverse)) (ih h)

theorem seam_row (q j : ℕ) (hi : i < r) :
    (seam r q j)[r-(i+1)+j]? = some (row i) := by
  rw [seam,List.getElem?_append_left (by simp [cols,rows]; omega),
    List.getElem?_append_right (by simp [cols])]
  simp only [cols,List.length_map,List.length_range,Nat.add_sub_cancel]
  rw [List.getElem?_eq_getElem (by simp [rows]; omega)]
  simp [rows,List.getElem_reverse]
  omega

theorem seam_live (r : ℕ) (hj : j < q) :
    (seam r q j)[r+j]? = some (col j) := by
  rw [seam,List.getElem?_append_right (by simp [rows,cols];omega)]
  simp [cols,rows,show r+j-(j+r) = 0 by omega,show q-j = q-(j+1)+1 by omega,List.range'_succ]

theorem seam_done (r q j : ℕ) :
    (seam r q (j+1))[j]? = some (col j) := by
  rw [seam,List.getElem?_append_left (by simp [cols,rows]; omega),
    List.getElem?_append_left (by simp [cols])]
  simp [cols]

theorem later_col {t : RectangleSchedule.Cell} (ht : t ∈ remainingColumns r q (j+1)) :
    j < t.2 := by
  obtain ⟨k,hk,ht⟩ := List.mem_flatMap.mp ht
  rw [(mem_column.mp ht).2]
  simp only [List.mem_range'_1] at hk
  omega

theorem column_spent (T : BitTable (remainingColumns r q (j+1))) : pending Prod.snd j T = 0 := by
  unfold pending
  apply Finset.sum_eq_zero
  intro c hc
  have pos := later_col (List.mem_toFinset.mp hc)
  simp [pos.ne']

namespace Geometry
variable {g : Geometry} (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j)

/-- A legal geometric target with identical spectators always exists.
This uses only the inverse of each exact compressed block. -/
theorem column_continuation (signs : g.Opposite r q) (hj : j < q) :
    ∃ y : g.ColumnEnd r q j, Unchanged r (column r j) x y := by
  by_contra! h
  have e : columnMap signs hj (Pi.single x 1) = 0 := by
    funext y
    rw [column_entry, if_neg (h y)]
    rfl
  have eq : (Pi.single x 1 : _ → ℂ) = 0 :=
    (crossing r hj).injective (splits signs) (e.trans (map_zero _).symm)
  exact one_ne_zero (by simpa using congrFun eq x : (1 : ℂ) = 0)

theorem width_pending (eq : Unchanged r (column r j) x y) (hi : i < r) :
    pending Prod.fst i x.bits = booked x.bits (i,j) + pending Prod.fst i y.bits := by
  have dis : Disjoint (column r j).toFinset (remainingColumns r q (j+1)).toFinset := by
    apply Finset.disjoint_left.mpr
    intro t ht hu
    exact (later_col (List.mem_toFinset.mp hu)).ne' (mem_column.mp (List.mem_toFinset.mp ht)).2
  unfold pending
  rw [List.toFinset_append,Finset.sum_union dis]
  congr 1
  · rw [Finset.sum_eq_single_of_mem (i,j) (List.mem_toFinset.mpr (mem_column.mpr ⟨hi,rfl⟩))]
    · have mem := List.mem_append_left (remainingColumns r q (j+1))
        ((mem_column (c := (i,j)) (j := j)).mpr ⟨hi,rfl⟩)
      simp only [booked,dif_pos mem,true_and]
    · intro t ht hne
      have ne : t.1 ≠ i := fun e => hne (Prod.ext e (mem_column.mp (List.mem_toFinset.mp ht)).2)
      simp [ne]
  · apply Finset.sum_congr rfl
    intro t ht
    have h := List.mem_toFinset.mp ht
    rw [dif_pos (List.mem_append_right _ h),dif_pos h]
    simp only [eq.bits ⟨t,h⟩]


namespace ColumnStart

def old (i : ℕ) := x.shape (r-i+j)
def oldShape (i : ℕ) : Shape (x.old i).card := ⟨x.old i,rfl⟩
def live := x.shape (r+j+1)

def active (i : ℕ) := width r x (i,j)
def oldLength (i : ℕ) := (x.old (i+1)).card - (x.old i).card

theorem oldLink (hi : i < r) :
    g.Link x.bits (row i) (x.old (i+1)) (x.old i) := by
  have h := x.link _ _ (seam_row q j hi)
  rw [show r-(i+1)+j+1 = r-i+j by omega] at h
  exact h

theorem liveLink (hj : j < q) : g.Link x.bits (col j) (x.old 0) x.live := by
  simpa only [old,live,Nat.sub_zero] using x.link _ _ (seam_live r hj)

theorem start (hj : j < q) : (x.old 0).card ≤ x.live.card :=
  size_le (x.liveLink hj).1.le

theorem oldLen (hi : i < r) :
    (x.old (i+1)).card = (x.old i).card + x.oldLength i := by
  exact (Nat.add_sub_of_le (size_le (x.oldLink hi).1.le)).symm

theorem active_eq (hi : i < r) :
    x.active i = x.oldLength i + booked x.bits (i,j) := by
  simp only [active,width,vertex,show r-i+j-1 = r-(i+1)+j by omega]
  change (x.old (i+1)).card + booked x.bits (i,j) - (x.old i).card = _
  rw [x.oldLen hi]
  omega

theorem hit (hi : i < r) :
    x.active i = x.oldLength i ∨ x.active i = x.oldLength i + 1 := by
  rw [x.active_eq hi]
  simp only [booked]
  split_ifs <;> simp

def count : ℕ → ℕ
  | 0 => x.live.card
  | i+1 => count i + x.active i

theorem count_mono : Monotone x.count :=
  monotone_nat_of_le_succ (fun i => by rw [count]; exact Nat.le_add_right _ _)

def path (signs : g.Opposite r q) (hj : j < q) : (i : ℕ) → i ≤ r →
    RowPath (g.sign (col j)) (x.oldShape 0) x.live.card (x.oldShape i) (x.count i)
  | 0, _ => .nil
  | i+1, hi => .snoc (K := x.oldShape i) (n := x.count i) (h := x.active i) (path signs hj i (by omega)) (x.oldLen hi)
      (by
        have h : Valid (g.sign (row i)) (x.old i) (x.old (i+1)) := (x.oldLink hi).1
        rw [signs i hi j hj] at h
        exact h)
      (x.hit hi)

end ColumnStart

namespace ColumnEnd

def emitted (i : ℕ) := y.shape (r-i+j+1)

theorem newLink (hi : i < r) :
    g.Link y.bits (row i) (y.emitted (i+1)) (y.emitted i) := by
  have h := y.link _ _ (seam_row q (j+1) hi)
  rw [show r-(i+1)+(j+1)+1 = r-i+j+1 by omega] at h
  exact h

theorem completedLink :
    Valid (g.sign (col j)) (y.shape j) (y.emitted r) ∧
    (y.emitted r).card = (y.shape j).card + g.capacity (col j) := by
  simpa only [Link,hits,column_spent,Nat.add_zero,emitted,Nat.sub_self,Nat.zero_add]
    using y.link _ _ (seam_done r q j)

end ColumnEnd


variable {x y}

theorem Unchanged.first (eq : Unchanged r (column r j) x y) :
    x.live = y.emitted 0 :=
  ((unchanged_column x y).mp eq).2 (r+j+1) (Or.inr (by omega))

theorem Unchanged.last (eq : Unchanged r (column r j) x y) :
    x.old r = y.shape j := by
  simpa only [ColumnStart.old,Nat.sub_self,Nat.zero_add] using
    ((unchanged_column x y).mp eq).2 j (Or.inl le_rfl)

theorem Unchanged.emitted_step (eq : Unchanged r (column r j) x y) (hi : i < r) :
    (y.emitted (i+1)).card = (y.emitted i).card + x.active i := by
  have h₁ := (x.oldLink hi).2
  have h₂ := (y.newLink hi).2
  simp only [hits,width_pending x y eq hi] at h₁ h₂
  rw [x.active_eq hi]
  have := x.oldLen hi
  omega

theorem Unchanged.emitted_size (eq : Unchanged r (column r j) x y) (hi : i ≤ r) :
    (y.emitted i).card = x.count i := by
  induction i with
  | zero => rw [ColumnStart.count,eq.first]
  | succ i ih => rw [eq.emitted_step hi,ColumnStart.count,ih (by omega)]

namespace ColumnStart

variable (x) (signs : g.Opposite r q) (hj : j < q)

include signs hj in
theorem length_eq : x.count r = (x.old r).card + g.capacity (col j) := by
  obtain ⟨y,eq⟩ := column_continuation x signs hj
  rw [← eq.emitted_size le_rfl,eq.last,y.completedLink.2]

def Reads (y : g.ColumnEnd r q j) {i : ℕ} {B : Shape (x.count i)} (Y : Tableau B) : Prop :=
  ∀ u (h : u ≤ i), (take Y (x.count_mono h)).1.val = y.emitted u

variable {x}

theorem Reads.tip {B : Shape (x.count i)} {Y : Tableau B} (e : x.Reads y Y) :
    B.val = y.emitted i := by
  have h := e i le_rfl
  rw [take_full] at h
  exact h

theorem Reads.prev {B : Shape (x.count (i+1))} {Y : Tableau B} (e : x.Reads y Y) :
    x.Reads y (take Y (x.count_mono (Nat.le_succ i))).2 := by
  intro u h
  rw [RowPath.take_take]
  exact e u (h.trans (Nat.le_succ i))

theorem faces (hi : i ≤ r) {B : Shape (x.count i)} (Y : Tableau B) (e : x.Reads y Y) :
    (x.path signs hj i hi).faces Y = (column i j).map (face r x y) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [show column (i+1) j = column i j ++ [(i,j)] by
      simp [column,List.range_succ], List.map_append,List.map_singleton]
    change (x.path signs hj i (by omega)).faces (take Y (x.count_mono (Nat.le_succ i))).2 ++
      [⟨x.active i,x.old i,x.old (i+1),(take Y (x.count_mono (Nat.le_succ i))).1.val,B.val⟩] = _
    have prev := ih (by omega) _ e.prev
    refine congrArg₂ List.append prev ?_
    have l := e.prev.tip
    have h := e.tip
    rw [l,h]
    simp only [face,vertex,old,ColumnEnd.emitted,show r-i+j-1 = r-(i+1)+j by omega,
      show r-(i+1)+j+1 = r-i+j by omega]
    rfl

theorem tile_entry (eq : Unchanged r (column r j) x y)
    {B : Shape (x.count r)} (Y : Tableau B) (e : x.Reads y Y) :
    (x.path signs hj r le_rfl).tileProduct Y = columnMap signs hj (Pi.single x 1) y := by
  rw [column_entry,if_pos eq,RowPath.tileProduct,faces signs hj le_rfl Y e,columnFaces]


/-- The same matrix entry in the actual signed induction sweep on
arbitrary tableaux reading the new frontier. The ingoing superposition
is unrestricted and both terminal tableau indices are present. -/
theorem sweep (eq : Unchanged r (column r j) x y)
    (u : ColumnInput (x.oldShape 0) x.live.card) (Q : Tableau (x.oldShape r))
    {B : Shape (x.count r)} (Y Z : Tableau B) (e : x.Reads y Y) :
    let p := x.path signs hj r le_rfl
    let len := x.length_eq signs hj
    Young.Cut.sweepAt len ((p.input u).prepare len (g.sign (col j)) Q) ⟨B,Y,Z⟩ =
      (Young.Cut.rightAt len (g.sign (col j)) Q Z : ℂ) *
      (p.emitted Y * columnMap signs hj (Pi.single x 1) y *
        u.eval (g.sign (col j)) (take Y p.grows).2) := by
  dsimp only
  rw [RowPath.sweep,tile_entry signs hj eq Y e]

end ColumnStart
end Geometry
end Fourier.RectangleSchedule
