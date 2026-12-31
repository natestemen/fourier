import Fourier.StaircaseExchangeProgram
import Fourier.FrontierPlacement

/-!
# A common rectangular array for superposed real word lengths

Within a column the two sides occupy separate banks of c slots.
Erasing inactive cells gives the exact open-rectangle schedule. This
also proves the order for the inverse sweep with the banks reversed.
-/

namespace Fourier.Staircase.Exchange.Array
open RectangleSchedule CliffordT

structure Slot where
  bank : Bool
  index : ℕ
  column : ℕ

def bank (c j : ℕ) (d : Bool) := (List.range c).map fun i => Slot.mk d i j

def lane (c j : ℕ) := bank c j false ++ bank c j true

def order (c q : ℕ) := (List.range q).flatMap (lane c)

def sectionAt (a n : ℕ) (s : Slot) : Option Cell :=
  if s.index < n then some (a+s.index,s.column) else none

def active (x y : ℕ) (s : Slot) :=
  if s.bank then sectionAt x y s else sectionAt 0 x s

variable {x y c q n : ℕ}

theorem bank_filter (a j : ℕ) (d : Bool) (h : n ≤ c) :
    (bank c j d).filterMap (sectionAt a n) =
      (List.range n).map (fun i => (a+i,j)) := by
  induction c,h using Nat.le_induction with
  | base =>
    have aux (k : ℕ) (hk : k ≤ n) :
        (bank k j d).filterMap (sectionAt a n) = (List.range k).map (fun i => (a+i,j)) := by
      induction k with
      | zero => rfl
      | succ k ih =>
        rw [bank,List.range_succ,List.map_append,List.filterMap_append,← bank,ih (by omega)]
        simp [sectionAt,show k < n by omega]
    exact aux _ le_rfl
  | succ c h ih =>
    rw [bank,List.range_succ,List.map_append,List.filterMap_append,← bank,ih]
    simp [sectionAt,Nat.not_lt.mpr h]

theorem lane_filter (l : x ≤ c) (r : y ≤ c) (j : ℕ) :
    (lane c j).filterMap (active x y) = column (x+y) j := by
  have left : (bank c j false).filterMap (active x y) =
      (bank c j false).filterMap (sectionAt 0 x) := by rw [bank,List.filterMap_map,List.filterMap_map];rfl
  have right : (bank c j true).filterMap (active x y) =
      (bank c j true).filterMap (sectionAt x y) := by rw [bank,List.filterMap_map,List.filterMap_map];rfl
  rw [lane,List.filterMap_append,left,right,bank_filter _ _ _ l,bank_filter _ _ _ r,
    column,List.range_add,List.map_append,List.map_map]
  simp [Function.comp_def]

theorem order_filter (l : x ≤ c) (r : y ≤ c) (q : ℕ) :
    (order c q).filterMap (active x y) = cells (x+y) q := by
  induction q with
  | zero => rfl
  | succ q ih =>
    rw [order,List.range_succ,List.flatMap_append,List.flatMap_singleton,List.filterMap_append,
      ← order,ih,lane_filter l r,cells_succ]

theorem reverse_filter (l : x ≤ c) (r : y ≤ c) (q : ℕ) :
    (order c q).reverse.filterMap (active x y) = (cells (x+y) q).reverse := by
  rw [List.filterMap_reverse,order_filter l r]

theorem order_length (c q : ℕ) : (order c q).length = 2*c*q := by
  induction q with
  | zero => simp [order]
  | succ q ih =>
    rw [order,List.range_succ,List.flatMap_append,List.flatMap_singleton,List.length_append,
      ← order,ih,Nat.mul_succ]
    simp [lane,bank,two_mul]

def emit (w : Slot → Circuit n) (xs : List Slot) := xs.flatMap w

theorem emit_length {K : ℕ} {w : Slot → Circuit n} {xs : List Slot}
    (cost : ∀ i ∈ xs, (w i).length ≤ K) : (emit w xs).length ≤ xs.length*K := by
  induction xs with
  | nil => simp [emit]
  | cons i xs ih =>
    rw [emit,List.flatMap_cons,List.length_append,← emit,List.length_cons,Nat.succ_mul,
      Nat.add_comm (xs.length*K)]
    exact Nat.add_le_add (cost _ List.mem_cons_self) (ih fun j hj => cost j (List.mem_cons_of_mem _ hj))

theorem program_cost {K : ℕ} {w : Slot → Circuit n}
    (cost : ∀ i ∈ order c q, (w i).length ≤ K) :
    (emit w (order c q)).length ≤ 2*c*q*K ∧ (reverse (emit w (order c q))).length ≤ 2*c*q*K := by
  rw [reverse_length,← order_length]
  exact ⟨emit_length cost,emit_length cost⟩

end Fourier.Staircase.Exchange.Array
