import Fourier.PrimaryBoard

/-!
# The two terminal rectangles are related by a whole-run exchange

The run permutation acts on the indices of the pieces, including
all zero-length pieces. Its three physical cuts are exactly those
of the requested stable exchange of the two words.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry

variable {N n k q : ℕ} (V : Series N q) (D : YoungDiagram) (xs ys : List ℕ)

def bandsPlan (xs ys : List ℕ) : Plan (xs ++ ys).length :=
  ⟨0,xs.length,(xs ++ ys).length,Nat.zero_le _,by simp,le_rfl⟩

theorem band_lookup (i : Fin (xs ++ ys).length) :
    (ys ++ xs)[((bandsPlan xs ys).perm i).val]? = (xs ++ ys)[i.val]? := by
  have bound : i.val < xs.length + ys.length := lt_of_lt_of_eq i.isLt List.length_append
  rw [Plan.at_slot]
  simp only [bandsPlan,Plan.x,Plan.y,List.length_append,Nat.not_lt_zero,if_false,if_pos bound,
    Nat.add_sub_cancel_left,Nat.sub_zero]
  by_cases h : i.val < xs.length
  · rw [if_pos h,List.getElem?_append_left h,List.getElem?_append_right (by omega)]
    rw [show i.val + ys.length - ys.length = i.val by omega]
  · rw [if_neg h,List.getElem?_append_right (not_lt.mp h),List.getElem?_append_left (by omega)]

theorem joint_exchanged :
    Exchanged (joint V D (xs ++ ys)) (joint V D (ys ++ xs)) (bandsPlan xs ys) q := by
  refine ⟨rfl,rfl,fun i => ?_,fun _ _ => rfl⟩
  exact congrArg (fun a : Option ℕ => a.getD 0) (band_lookup xs ys i)

theorem joint_plan (P : Plan N) (base : D.card = P.a) (hx : xs.sum = P.x) (hy : ys.sum = P.y) :
    RowPlan (joint V D (xs ++ ys)) (bandsPlan xs ys) P := by
  refine ⟨base.symm,?_,?_⟩
  · change P.b = rowRank (joint V D (xs ++ ys)) xs.length
    rw [joint_row _ _ _ (by simp),List.take_left,base,hx,Plan.x,Nat.add_sub_of_le P.ab]
  · change P.c = rowRank (joint V D (xs ++ ys)) (xs ++ ys).length
    rw [joint_row _ _ _ le_rfl,List.take_length,List.sum_append,base,hx,hy,Plan.x,Plan.y]
    have := P.ab
    have := P.bc
    omega

theorem swap_port (W : Series (n+k) q) (start : W.cut 0 = n)
    (total : D.card + (ys ++ xs).sum = n+k) :
    Port (joint W D (ys ++ xs)) (xs ++ ys).length q (n+k) n k := by
  rw [show (xs ++ ys).length = (ys ++ xs).length by simp [Nat.add_comm]]
  exact port W start D _ total

theorem swap_admits {T : Fill D} {U : Fill (V.D 0)} {z : Label N → ℂ}
    (h : Admits (joint V D (ys ++ xs)) (ys ++ xs).length q T U z) :
    Admits (joint V D (ys ++ xs)) (xs ++ ys).length q T U z := by
  rw [show (xs ++ ys).length = (ys ++ xs).length by simp [Nat.add_comm]]
  exact h

end Fourier.Primary
