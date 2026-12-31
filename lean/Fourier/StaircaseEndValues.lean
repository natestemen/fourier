import Fourier.StaircaseEndRank

/-!
# Values emitted at a run boundary

Subtracting the one-based second coordinate gives the upper endpoint.
Subtract one more for the lower endpoint. A missing row receives the
same default in both banks so its interval is empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip Young Young.StripSeed Finset LocalRows

variable {k b r : ℕ} {s : Orientation} {A B : YoungDiagram} {i : Fin k}

def value (b : ℕ) (high : Bool) (x : Cell) := b+x.1-(x.2+if high then 0 else 1)

def goal (F : Finset Cell) (b : ℕ) (high : Bool) (j : Fin r) :=
  if high then hi F b j else lo F b j

def spare (b j : ℕ) := b+b+j

theorem minimum {F : Finset Cell} {x : Cell} (mem : x ∈ F) (e : extreme F true x) :
    first F x.1 = x.2 := by
  let R := F.filter (fun y => y.1 = x.1)
  have h : x ∈ R := mem_filter.mpr ⟨mem,rfl⟩
  rw [first,dif_pos (show R.Nonempty from ⟨x,h⟩)]
  apply le_antisymm (inf'_le _ h)
  apply le_inf'
  exact fun y hy => le_of_not_gt (e y (mem_filter.mp hy).1 (mem_filter.mp hy).2)

theorem maximum {F : Finset Cell} {x : Cell} (mem : x ∈ F) (e : extreme F false x) :
    last F x.1 = x.2+1 := by
  rw [last]
  apply le_antisymm
  · apply Finset.sup_le
    intro y hy
    split
    · next eq => exact Nat.succ_le_succ (le_of_not_gt (e y hy eq))
    · exact Nat.zero_le _
  · simpa only [if_true] using (le_sup (f := fun y => if y.1 = x.1 then y.2+1 else 0) mem)

variable (v : Valid s A B) (cap : #(B.cells \ A.cells) ≤ k) {high : Bool}
local notation "V" => array (k := k) s A B
local notation "F" => cells s A B

include v cap in
theorem hit (m : mark V (prev s high) i) (j : Fin r)
    (e : count V (prev s high) i.val = j.val) (b : ℕ) :
    value b high (V i) = goal F b high j := by
  have x : 0 < (V i).1 := m.1
  have y : 0 < (V i).2 := positive m.1
  have lim := (criterion v cap high m.1).mp m
  have addr := selected v cap m b
  rw [e] at addr
  cases high
  · rw [goal,if_neg (by decide),lo,addr,key,maximum (contains m.1) lim]
    simp only [point,value,if_false,Bool.false_eq_true]
    simp only [array] at x y ⊢
    omega
  · rw [goal,if_pos rfl,hi,addr,key,minimum (contains m.1) lim]
    simp only [point,value,if_true]
    simp only [array] at x y ⊢
    omega

include v cap in
theorem miss (fit : B.card ≤ b) (j : Fin r)
    (e : count V (prev s high) k ≤ j.val) :
    spare b j.val = goal F b high j := by
  rw [total v cap] at e
  have addr : index F b j.val = b+j.val := by rw [index,dif_neg (not_lt.mpr e)]
  have h : ∀ x ∈ F, x.1 ≠ b+j.val := by
    intro x hx
    have h' := (Finset.mem_sdiff.mp (show x ∈
      (Peel.Diagram.turn s B).cells \ (Peel.Diagram.turn s A).cells by
        rw [← changes]; exact hx)).1
    have u := (Contents.Shape.cell_bounds
      (⟨_,rfl⟩ : Contents.Shape (Peel.Diagram.turn s B).card) h').1
    rw [Peel.Diagram.card] at u
    omega
  have l : last F (b+j.val) = 0 :=
    Nat.eq_zero_of_le_zero (Finset.sup_le fun x hx => by simp [h x hx])
  have f : first F (b+j.val) = 0 := by
    rw [first,dif_neg]
    rintro ⟨x,hx⟩
    exact h x (mem_filter.mp hx).1 (mem_filter.mp hx).2
  simp only [goal,hi,lo,addr,l,f,ite_self,spare,Nat.sub_zero,Nat.add_assoc]

end Fourier.Staircase.Profile.EdgeScan
