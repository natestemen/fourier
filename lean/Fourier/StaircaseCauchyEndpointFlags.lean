import Fourier.StaircaseCauchyEndpointSort

/-!
# Conversion from sorted keys to the two live-prefix arrays

The first K records suffice. Their high bit is complemented only
after sorting, converting the missing-value marker to a presence bit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends

def shrink {d : ℕ} (x : Bits (d+1)) : Bits (d+1) :=
  fun i => if i = Fin.last d then true ^^ x i else x i

theorem present (d z : ℕ) : shrink (Rect.code d z false) = Rect.code d z true := by
  funext i
  cases i using Fin.lastCases <;> simp [shrink,Rect.code]

theorem missing (d : ℕ) : shrink (Band.vacant d) = fun _ => false := by
  funext i
  cases i using Fin.lastCases <;> simp [shrink,Band.vacant,Rect.code,Compact.binary_zero]

theorem line {m d : ℕ} {I : Type} [Fintype I] [LinearOrder I] {v : I → ℕ}
    {y : Fin m → Bits (d+1)} (h : Band.Hits v y) (order : Monotone (Compare.value ∘ y))
    (i : Fin m) : shrink (y i) = Compact.line d v i.val := by
  by_cases e : i.val < Fintype.card I
  · obtain ⟨x,eq⟩ := Compact.rank_surjective (I := I) e
    obtain ⟨j,t,atJ⟩ := Band.position h order x
    have ji : i = j := Fin.ext (t.trans eq).symm
    rw [ji,atJ,present,t,Compact.line_at]
  · rw [Band.tail h order i (not_lt.mp e),missing,Compact.line_off _ _ (not_lt.mp e)]

def embed (a : Plan) (i : Fin a.K) : Rows.Room a :=
  i.castLE (le_trans (by omega : a.K ≤ 2*a.K) (Shared.capacity a).1)

def flag (a : Plan) (u : Compact.Fields a) : Compact.Form (Fields a) :=
  let bit := Compact.Form.pin (u.1,embed a u.2.1,u.2.2)
  if u.2.2 = Fin.last a.d then Compact.Form.plus (.lit true) bit else bit

def pack (a : Plan) (o : ℕ) : Compact.Sheet (extra a) (Compact.Fields a) :=
  (Sort.both a o).step (Compact.index a) (flag a)

theorem pack_size (a : Plan) (o : ℕ) :
    (pack a o).size ≤ (Sort.both a o).size + 2*(a.K*(a.d+1))*1 := by
  refine (Sort.both a o).step_cost (Compact.index a) (flag a) 1 ?_
  intro u
  by_cases e : u.2.2 = Fin.last a.d <;> simp [flag,e,Compact.Form.plus,Compact.Form.gates]

theorem read_pack (a : Plan) (o : ℕ) (x : Bits (extra a)) (b : Bool) (j : Fin a.K) :
    (fun i => (pack a o).read x (b,j,i)) = shrink (Sort.view (Sort.both a o) b x (embed a j)) := by
  funext i
  by_cases e : i = Fin.last a.d <;>
    simp [pack,Compact.Sheet.step_read,flag,e,shrink,Sort.view]

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) {o : ℕ} {T : Table a}
    (offset : w.offset = (o:ℝ)) (fit : Fits R S a.d o) (h : Covers R S T) (v : Bool)

include offset fit h in
theorem pack_correct (b : Bool) (j : Fin a.K) (i : Fin (a.d+1)) :
    (pack a o).read (profile a v T) (b,j,i) = Compact.table (Deck.geometry c w) b j.val i := by
  have e := read_pack a o (profile a v T) b j
  cases b with
  | false =>
    have t := Sort.sorted_hits h fit v false (row_hits c w offset fit h)
    rw [line t (Sort.both_order _ _ _ _)] at e
    exact congrFun e i
  | true =>
    have t := Sort.sorted_hits h fit v true (col_hits c w offset fit h)
    rw [line t (Sort.both_order _ _ _ _)] at e
    exact congrFun e i

end Ends
end Cuts
end Fourier.Staircase.Cauchy
