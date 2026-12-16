import Fourier.BenesProgram

/-!
# Generating the physical switch and panel operations

Every switch carries its actual adjacent ambient positions. The
bank has the same physical locations, cost, and call list on every
classical control branch. A panel is one stable interval primitive.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut Equiv

variable {N a n x y : ℕ}

def Switch.atOffset (s : Switch n) (a : ℕ) (fit : a+n ≤ N) : Switch N :=
  ⟨⟨a+s.a.val,by omega⟩,⟨a+s.b.val,by omega⟩,by have := s.adj;dsimp;omega,s.enabled⟩

theorem Switch.shift_perm (s : Switch n) (a : ℕ) (fit : a+n ≤ N) :
    (s.atOffset a fit).perm = put a fit s.perm := by
  simp only [Switch.perm,atOffset]
  split
  · exact (put_swap fit s.a s.b).symm
  · rw [map_one]

def bankAt (a : ℕ) (fit : a+n ≤ N) (c : Fin n → Bool) : ℕ → Program N
  | 0 => .empty
  | j+1 =>
    if h : j < n/2 then .seq (bankAt a fit c j)
      (.gate (.adjacent ((Good.setting c ⟨j,h⟩).atOffset a fit)))
    else bankAt a fit c j

theorem bank_perm (fit : a+n ≤ N) (c : Fin n → Bool) (j : ℕ) :
    (bankAt a fit c j).perm = put a fit (Good.layers c j) := by
  induction j with
  | zero => simp [bankAt,Program.perm,Good.layers]
  | succ j ih =>
    rw [bankAt,Good.layers,Good.stage,map_mul]
    split
    · rw [Program.perm,Program.perm,Gate.perm,Switch.shift_perm,ih]
    · rw [ih,map_one,one_mul]

theorem bank_valid (fit : a+n ≤ N) (c : Fin n → Bool) (j : ℕ) :
    (bankAt a fit c j).Valid ∧ (bankAt a fit c j).Within a n ∧ (bankAt a fit c j).calls = [] := by
  induction j with
  | zero => exact ⟨by trivial,by trivial,rfl⟩
  | succ j ih =>
    rw [bankAt]
    split
    · refine ⟨⟨ih.1,by trivial⟩,⟨ih.2.1,?_⟩,by rw [Program.calls,ih.2.2];rfl⟩
      simp only [Program.Within,Gate.Within,Switch.atOffset,Good.setting,even,odd]
      omega
    · exact ih

theorem bank_cost (fit : a+n ≤ N) (c : Fin n → Bool) (j : ℕ) (hj : j ≤ n/2) :
    (bankAt a fit c j).localCount = j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [bankAt,dif_pos (show j < n/2 from hj),Program.localCount,ih (by omega)]
    rfl

theorem bank_public (fit : a+n ≤ N) (c d : Fin n → Bool) (j : ℕ) :
    (bankAt a fit c j).clear = (bankAt a fit d j).clear := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [bankAt,bankAt]
    split
    · rw [Program.clear,Program.clear,ih]
      rfl
    · exact ih

def leafAt (a n : ℕ) (fit : a+n ≤ N) : Program N :=
  if eq : n = 3 then
    .gate (.adjacent ((⟨⟨1,by omega⟩,⟨2,by omega⟩,rfl,true⟩ : Switch n).atOffset a fit))
  else .empty

theorem leaf_perm (fit : a+n ≤ N) (small : n < 4) :
    (leafAt a n fit).perm = put a fit (gather n) := by
  rw [← leaf_spec small,leafAt,leaf]
  split
  · rw [Program.perm,Gate.perm,Switch.shift_perm]
    rfl
  · rw [Program.perm,map_one]

theorem leaf_valid (fit : a+n ≤ N) :
    (leafAt a n fit).Valid ∧ (leafAt a n fit).Within a n ∧ (leafAt a n fit).calls = [] := by
  rw [leafAt]
  split
  · refine ⟨by trivial,?_,rfl⟩
    change a ≤ a+1 ∧ a+2 < a+n
    omega
  · exact ⟨by trivial,by trivial,rfl⟩

def exchangeAt (a x y : ℕ) (fit : a+(x+y) ≤ N) : Program N :=
  .call ⟨.panel,x+y⟩ (.gate (.panel a x y fit false))

theorem exchange_perm (fit : a+(x+y) ≤ N) :
    (exchangeAt a x y fit).perm = put a fit (exchange x y) := rfl

theorem exchange_valid (fit : a+(x+y) ≤ N) (pos : 0 < x+y) :
    (exchangeAt a x y fit).Valid :=
  ⟨pos,Children.leaf _,by trivial⟩

structure Realizes (p : Program N) (a : ℕ) (fit : a+n ≤ N) (g : GroupN n)
    (kind : Kind) : Prop where
  perm : p.perm = put a fit g
  inside : p.Within a n
  valid : p.Valid
  called : p.calls = [⟨kind,n⟩]

end Fourier.Benes
