import Fourier.PrimaryPlans

/-!
# Exact order of primary mixed jobs

Every ordered pair of piece indices occurs once, also for an adjoint
traversal and at padded widths. Replacing each length by its public
capacity leaves the entire list of moves and prefix names unchanged.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Layout

theorem line_pair {y : Slot} (x : Slot) {ys : List Slot} (h : y ∈ ys) :
    ∃ m ∈ line x ys, m.x = x ∧ m.y = y := by
  induction ys with
  | nil => contradiction
  | cons z zs ih =>
    rw [line]
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨_,List.mem_cons_self,rfl,rfl⟩
    obtain ⟨m,hm,hx,hy⟩ := ih h
    exact ⟨m.shift [z],List.mem_cons_of_mem _ (List.mem_map_of_mem hm),hx,hy⟩

theorem cross_pair {x y : Slot} {xs ys : List Slot} (h : x ∈ xs) (k : y ∈ ys) :
    ∃ m ∈ cross xs ys, m.x = x ∧ m.y = y := by
  induction xs with
  | nil => contradiction
  | cons z zs ih =>
    rw [cross]
    rcases List.mem_cons.mp h with rfl | h
    · obtain ⟨m,hm,hx,hy⟩ := line_pair x k
      exact ⟨m,List.mem_append_right _ hm,hx,hy⟩
    obtain ⟨m,hm,hx,hy⟩ := ih h
    exact ⟨m.shift [z],List.mem_append_left _ (List.mem_map_of_mem hm),hx,hy⟩

namespace Pair
variable (p : Pair)

abbrev Cells := Fin (p.entries false).length × Fin (p.entries true).length

def position (i : Fin p.ribbons.length) : p.Cells :=
  let h := p.ribbons_pair (p.ribbons.get_mem i)
  (⟨_,List.mem_range.mp (row_slots h.1).2.2⟩,⟨_,List.mem_range.mp (row_slots h.2).2.2⟩)

theorem position_onto : Function.Surjective p.position := by
  rintro ⟨i,j⟩
  let x := Slot.mk false 0 i.val
  let y := Slot.mk true 0 j.val
  have u : x ∈ p.names false := List.mem_map_of_mem (List.mem_range.mpr i.isLt)
  have v : y ∈ p.names true := List.mem_map_of_mem (List.mem_range.mpr j.isLt)
  have both : ∃ m ∈ p.ribbons, m.x = x ∧ m.y = y := by
    rw [ribbons]
    split
    · exact cross_pair u v
    obtain ⟨m,hm,hx,hy⟩ := cross_pair v u
    exact ⟨m.flip,List.mem_map_of_mem (List.mem_reverse.mpr hm),hy,hx⟩
  obtain ⟨m,hm,hx,hy⟩ := both
  obtain ⟨t,ht⟩ := List.mem_iff_get.mp hm
  refine ⟨t,Prod.ext (Fin.ext ?_) (Fin.ext ?_)⟩
  · exact congrArg Slot.band ((congrArg Move.x ht).trans hx)
  · exact congrArg Slot.band ((congrArg Move.y ht).trans hy)

def order : Fin p.ribbons.length ≃ p.Cells :=
  Equiv.ofBijective p.position ((Fintype.bijective_iff_surjective_and_card _).mpr
    ⟨p.position_onto,by simp [Cells,ribbons_count]⟩)

theorem weight_position (i : Fin p.ribbons.length) :
    p.weight (p.ribbons.get i).x = (p.entries false).get (p.order i).1 ∧
    p.weight (p.ribbons.get i).y = (p.entries true).get (p.order i).2 := by
  obtain ⟨x,y⟩ := p.ribbons_pair (p.ribbons.get_mem i)
  constructor
  · rw [weight,(row_slots x).1,List.getElem?_eq_getElem
      (List.mem_range.mp (row_slots x).2.2),Option.getD_some]
    rfl
  · rw [weight,(row_slots y).1,List.getElem?_eq_getElem
      (List.mem_range.mp (row_slots y).2.2),Option.getD_some]
    rfl

end Pair

end Fourier.Primary

namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Layout

set_option exponentiation.threshold 8192
variable {n b N p r a : ℕ} {P : Plan n} (A : Saved P b) (m : Task b) (z : ℕ)

def Pair.ofLists (xs ys : List ℕ) (s : Bool → Strip.Orientation) : Pair where
  entries d := if d then ys else xs
  sign := s

def Pair.listOrder (xs ys : List ℕ) (s : Bool → Strip.Orientation) :
    Fin (Pair.ofLists xs ys s).ribbons.length ≃ Fin xs.length × Fin ys.length :=
  (Pair.ofLists xs ys s).order

theorem Pair.listWeight (xs ys : List ℕ) (s : Bool → Strip.Orientation)
    (i : Fin (Pair.ofLists xs ys s).ribbons.length) :
    let p := Pair.ofLists xs ys s
    p.weight (p.ribbons.get i).x = xs.get (Pair.listOrder xs ys s i).1 ∧
    p.weight (p.ribbons.get i).y = ys.get (Pair.listOrder xs ys s i).2 :=
  (Pair.ofLists xs ys s).weight_position i

def sideSigns (m : Task b) (z : ℕ) (d : Bool) :=
  if d then (m.signs z).2 else (m.signs z).1

def publicPair (m : Task b) (z : ℕ) :=
  Pair.ofLists (leftCaps m z) (rightCaps m z) (sideSigns m z)

theorem public_bound (d : Bool) :
    List.Forall₂ (· ≤ ·) ((pair A m z).entries d) ((publicPair m z).entries d) := by
  cases d <;> simp only [pair,publicPair,Pair.ofLists,Bool.false_eq_true,if_true,if_false]
  · exact (cover_pair m z A).1
  · exact (cover_pair m z A).2

theorem public_ribbons : (pair A m z).ribbons = (publicPair m z).ribbons := by
  have e (d : Bool) : (pair A m z).names d = (publicPair m z).names d := by
    rw [Pair.names,Pair.names,(public_bound A m z d).length_eq]
  rw [Pair.ribbons,Pair.ribbons,e,e]
  rfl

theorem public_weight (t : Slot) : (pair A m z).weight t ≤ (publicPair m z).weight t := by
  have cover := public_bound A m z t.side
  by_cases h : t.band < ((pair A m z).entries t.side).length
  · have k := h.trans_eq cover.length_eq
    rw [Pair.weight,Pair.weight,List.getElem?_eq_getElem h,List.getElem?_eq_getElem k]
    exact cover.get h k
  · rw [Pair.weight,List.getElem?_eq_none (not_lt.mp h)]
    exact Nat.zero_le _

def mixedOrder (m : Task b) (N : ℕ) :
    Fin (publicPair m (cutWidth b N)).ribbons.length ≃ MixedJobs m N :=
  Pair.listOrder (leftCaps m (cutWidth b N)) (rightCaps m (cutWidth b N)) (sideSigns m (cutWidth b N))

theorem mixed_capacity (i : Fin (publicPair m (cutWidth b N)).ribbons.length) :
    let q := publicPair m (cutWidth b N)
    let f := pair A m (cutWidth b N)
    let u := q.ribbons.get i
    f.weight u.x + f.weight u.y ≤
      (leftCaps m (cutWidth b N)).get (mixedOrder m N i).1 +
      (rightCaps m (cutWidth b N)).get (mixedOrder m N i).2 := by
  let z := cutWidth b N
  obtain ⟨x,y⟩ := Pair.listWeight (leftCaps m z) (rightCaps m z) (sideSigns m z) i
  let t := (publicPair m z).ribbons.get i
  exact Nat.add_le_add ((public_weight A m z t.x).trans_eq x) ((public_weight A m z t.y).trans_eq y)

theorem mixed_slot (i : Fin (publicPair m (cutWidth b N)).ribbons.length)
    {K D : YoungDiagram} (sub : K ≤ D)
    (size : let f := pair A m (cutWidth b N)
            let u := (publicPair m (cutWidth b N)).ribbons.get i
            D.card = K.card + (f.weight u.x + f.weight u.y)) :
    Fintype.card (DiagramWindow.Ribbon.Component K D) ≤
      (assign m N a p r (.inl (mixedOrder m N i))).K := by
  apply assigned_mixed sub
  dsimp only at size
  rw [size,Nat.add_sub_cancel_left]
  exact mixed_capacity (N := N) A m i

end Fourier.Primary
