import Fourier.StaircaseSweepEdge

/-!
# Concrete common-width tape for all the interior frontiers

The shape portion is a concatenation of the individual edge arrays.
At every step it occupies at most 2b pairs. The unspent mixed bits use
one wire apiece. No array of the area's worth of shapes is required.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Store
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks RectangleSchedule.UnitGrid.Chunks.Binary
open RectangleSchedule.Geometry Young.Cut.Panel CliffordT

variable {r q b m : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

def count (g : Geometry) (a : Frontier) := ∑ i : Fin a.length, g.capacity (a.get i)

theorem count_sum : count g a = (a.map g.capacity).sum := by
  rw [count,← List.sum_ofFn]
  exact congrArg List.sum ((List.map_ofFn (g := g.capacity) (f := a.get)).symm.trans
    (congrArg (List.map g.capacity) (List.ofFn_get a)))

theorem count_bound (ready : Ready r q a cs) (fit : g.rank q ≤ b) (bal : g.rank q = rowRank g r) :
    count g a ≤ 2*b := by
  obtain ⟨_,_,route⟩ := ready
  rw [count_sum,← (route.perm.map g.capacity).sum_eq,initial,List.map_append,List.sum_append]
  have right (n : ℕ) : g.right.card + ((rows n).map g.capacity).sum = rowRank g n := by
    induction n with
    | zero => simp [rows,rowRank]
    | succ n ih =>
      rw [show rows (n+1) = Edge.row n :: rows n by simp [rows,List.range_succ],
        List.map_cons,List.sum_cons,Nat.add_comm (g.capacity _),← Nat.add_assoc,ih,rowRank]
  have left (n : ℕ) : g.left.card + ((cols n).map g.capacity).sum = g.rank n := by
    induction n with
    | zero => simp [cols,Geometry.rank]
    | succ n ih =>
      rw [show cols (n+1) = cols n ++ [Edge.col n] by simp [cols,List.range_succ],
        List.map_append,List.sum_append,← Nat.add_assoc,ih,Geometry.rank]
      simp
  specialize right r
  specialize left q
  omega

abbrev Address (g : Geometry) (a : Frontier) :=
  Σ i : Fin a.length, Fin (g.capacity (a.get i))

def edge (x : g.Cut a cs) (j : Address g a) := position (change x j.1.val) j.2.val

def boxes (x : g.Cut a cs) : Fin (count g a) → Cell :=
  edge x ∘ finSigmaFinEquiv.symm

theorem boxes_fit (ready : Ready r q a cs) (fit : g.rank q ≤ b) (x : g.Cut a cs)
    (i : Fin (count g a)) : Fits b (boxes x i) := change_fit ready fit x _ _

theorem read_changes {x y : g.Cut a cs} (eq : boxes x = boxes y) (i : Fin a.length) :
    change x i.val = change y i.val := by
  ext c
  rw [listed _ (change_cap x i),listed _ (change_cap y i)]
  have e (j : Fin (g.capacity (a.get i))) :
      position (change x i.val) j.val = position (change y i.val) j.val := by
    simpa only [boxes,Function.comp_apply,Equiv.symm_apply_apply] using
      congrFun eq (finSigmaFinEquiv (n := fun k => g.capacity (a.get k)) ⟨i,j⟩)
  simp_rw [e]

/-- The next crossing reads the highest occupied address. No other
pending bit moves as a cell is processed. -/
def pending (m : ℕ) (x : BitTable cs) : Bits m := fun i =>
  if hi : i.val < cs.reverse.length then
    x ⟨cs.reverse[i.val],List.mem_reverse.mp (List.getElem_mem hi)⟩
  else false

theorem pending_inj (small : cs.length ≤ m) : Function.Injective (pending (cs := cs) m) := by
  intro x y h
  funext p
  obtain ⟨p,hp⟩ := p
  obtain ⟨i,hi,rfl⟩ := List.mem_iff_getElem.mp (List.mem_reverse.mpr hp)
  simpa only [pending,dif_pos hi] using congrFun h ⟨i,hi.trans_le (by simpa using small)⟩

theorem pending_cons {c : Cell} (fresh : c ∉ cs) (x : BitTable (c::cs)) (i : Fin m) :
    pending m x i = if i.val = cs.length then (expose fresh x).1
      else pending m (expose fresh x).2 i := by
  by_cases old : i.val < cs.reverse.length
  · have prev : i.val < (c::cs).reverse.length := by simp at old ⊢; omega
    have ne : i.val ≠ cs.length := by simp at old; omega
    rw [pending,pending,dif_pos prev,dif_pos old,if_neg ne]
    apply congrArg x
    apply Subtype.ext
    simp only [List.reverse_cons,List.getElem_append_left old]
  · by_cases e : i.val = cs.length
    · have prev : i.val < (c::cs).reverse.length := by simp [e]
      rw [pending,dif_pos prev,if_pos e]
      apply congrArg x
      apply Subtype.ext
      simp [e]
    · have prev : ¬ i.val < (c::cs).reverse.length := by simp at old ⊢; omega
      rw [pending,pending,dif_neg prev,dif_neg old,if_neg e]

def wires (b m : ℕ) := m + Binary.width b (2*b)

def code (b m : ℕ) (x : g.Cut a cs) : Bits (wires b m) :=
  Fin.append (pending m x.bits) (array b (2*b) (boxes x))

theorem injective (ready : Ready r q a cs) (fit : g.rank q ≤ b) (bal : g.rank q = rowRank g r)
    (small : cs.length ≤ m) : Function.Injective (code b m (g := g) (a := a) (cs := cs)) := by
  intro x y h
  obtain ⟨hp,hb⟩ := pieces h
  have eq := array_inj (count_bound ready fit bal) (boxes_fit ready fit x) (boxes_fit ready fit y) hb
  refine Geometry.Cut.ext (pending_inj small hp) ?_
  funext i
  induction i with
  | zero => rw [x.start,y.start]
  | succ i ih =>
    by_cases hi : i < a.length
    · have e := read_changes eq ⟨i,hi⟩
      unfold change at e
      rw [ih,symmDiff_right_inj] at e
      exact YoungDiagram.ext e
    · rw [x.finish _ (by omega),y.finish _ (by omega)]

theorem wire_count (b m : ℕ) : wires b m = m + 4*b*sizeBits b := by
  unfold wires Binary.width
  ring

end Fourier.Staircase.Sweep.Store
