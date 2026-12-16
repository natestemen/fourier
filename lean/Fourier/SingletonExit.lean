import Fourier.SingletonExhaustion

/-!
# The two adjacent output chains of a scheduled rectangle

Read both axes in increasing edge-name order. On either leg the public
permutation has the same geometric kernel in these coordinates. A
one-box step has no incident match remaining in the exterior table.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip Arbitrary

variable {n k b j t u v : ℕ} {a : Frontier} {cs : List Cell} {s : Orientation}

theorem booked_le (T : BitTable cs) (i l : ℕ) :
    booked T (i,l) ≤ pending Prod.fst i T := by
  by_cases h : (i,l) ∈ cs
  · have aux := Finset.single_le_sum (s := cs.toFinset)
      (f := fun x => if hx : x ∈ cs then
        if x.1 = i ∧ T ⟨x,hx⟩ = true then 1 else 0 else 0)
      (fun _ _ => Nat.zero_le _) (List.mem_toFinset.mpr h)
    simpa only [booked,pending,dif_pos h,true_and] using aux
  · rw [booked,dif_neg h]; exact Nat.zero_le _

theorem raised_unmarked (x : (grid s).Cut a cs) (ht : t < n)
    (pos : a[n-(t+1)+j]? = some (row t))
    (size : (x.shape (n-(t+1)+j)).card = (x.shape (n-t+j)).card + 1) (l : ℕ) :
    booked x.bits (t,l) = 0 := by
  have e := (x.link _ _ pos).2
  change (x.shape (n-(t+1)+j)).card + pending Prod.fst t x.bits =
    (x.shape (n-(t+1)+j+1)).card + 1 at e
  rw [show n-(t+1)+j+1 = n-t+j by omega] at e
  have := booked_le x.bits t l
  omega

private theorem row_inside (p q : Frontier) {l h : ℕ} (lo : l ≤ t) (hi : t < h) :
    (p ++ rowList l h ++ q)[p.length+(h-(t+1))]? = some (row t) := by
  rw [List.append_assoc,List.getElem?_append_right (by omega),Nat.add_sub_cancel_left,
    List.getElem?_append_left (by simp [rowList];omega)]
  rw [rowList,List.getElem?_reverse (by simp;omega),List.getElem?_map]
  simp only [List.length_map,List.length_range']
  rw [List.getElem?_eq_getElem (by simp;omega),Option.map_some,List.getElem_range']
  congr 2
  omega

namespace Chunks.Window
variable (q : Window n b) (c : Bool)

def edges := if c then turn (after n q.task) else after n q.task
def waiting := if c then transposed q.rest else q.rest

abbrev LabelAt (s : Orientation) := (grid s).Cut (after n q.task) q.rest

def face (s : Orientation) : q.LabelAt s ≃ (grid s).Cut (q.edges c) (q.waiting c) := by
  cases c
  · exact Equiv.refl _
  · exact reflected s _ _

theorem face_at (x : q.LabelAt s) (ht : t ≤ n) :
    (q.face c s x).shape (n-t+q.height c) =
      x.shape (if c then n-q.task.1.hi+t else n-t+q.task.2.hi) := by
  cases c
  · rfl
  · change x.shape ((after n q.task).length - (n-t+q.task.1.hi)) =
      x.shape (n-q.task.1.hi+t)
    rw [q.finish.shuffle.2.2]
    have := q.legal.xr
    congr 1;omega

theorem edge_at (lo : (q.side c).lo ≤ t) (hi : t < (q.side c).hi) :
    (q.edges c)[n-(t+1)+q.height c]? = some (row t) := by
  have xl := q.legal.xl
  have xr := q.legal.xr
  have yl := q.legal.yl
  have yr := q.legal.yr
  cases c
  · change q.task.1.lo ≤ t at lo
    change t < q.task.1.hi at hi
    change (cut n q.task.2.lo q.task.2.hi q.task.1.hi)[n-(t+1)+q.task.2.hi]? = _
    let p := colList 0 q.task.2.lo ++ rowList q.task.1.hi n ++ colList q.task.2.lo q.task.2.hi
    have h := row_inside p (colList q.task.2.hi n) (Nat.zero_le _) hi
    rwa [show p.length+(q.task.1.hi-(t+1)) = n-(t+1)+q.task.2.hi by
      simp [p,colList,rowList];omega] at h
  · change q.task.2.lo ≤ t at lo
    change t < q.task.2.hi at hi
    change (turn (cut n q.task.2.lo q.task.2.hi q.task.1.hi))[n-(t+1)+q.task.1.hi]? = _
    let p := rowList q.task.2.hi n ++ colList 0 q.task.1.hi
    have h := row_inside p (colList q.task.1.hi n ++ rowList 0 q.task.2.lo) lo hi
    rw [show p.length+(q.task.2.hi-(t+1)) = n-(t+1)+q.task.1.hi by
      simp [p,colList,rowList];omega] at h
    simpa only [cut,turn_append,turn_rowList,turn_colList,p,List.append_assoc] using h


theorem face_bits {x y : q.LabelAt s} (h : x.bits = y.bits) :
    (q.face c s x).bits = (q.face c s y).bits := by
  cases c
  · exact h
  · exact congrArg (Mirror.canonical (after n q.task) q.rest).tableFlip h

theorem physical_entry (D : BandKernel) (x y : q.LabelAt s) :
    q.physical c D (Pi.single x 1) y = D.coeff (q.face c s y) (q.face c s x) := by
  cases c
  · change D.act (Pi.single x 1) y = D.coeff y x
    simp [BandKernel.act,Pi.single_apply]
  · change D.columnAct (Pi.single x 1) y =
      D.coeff (reflected s _ _ y) (reflected s _ _ x)
    simp [BandKernel.columnAct,BandKernel.columnCoeff_eq,Pi.single_apply]

theorem entry (U : Slots n k) (inside : q.Inside c U) (g : GroupN k)
    (x y : q.LabelAt s) :
    U.anyCarrier (axis (q.key c)) s q.finish g (Pi.single x 1) y =
      (U.rowBand s (q.height_le c) g).kernel.coeff (q.face c s y) (q.face c s x) := by
  rw [q.at_exit c _ _ inside,q.physical_entry]

end Chunks.Window
end Fourier.RectangleSchedule.UnitGrid
