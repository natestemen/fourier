import Fourier.StaircaseSweepMachine

/-!
# Carrying a single vertex between successive crossings

A cached diagram shares the processor bank. At index zero that bank
is clean, since the initial vertex is public. An edge routine is only
specified on basis labels of a legal cut. The backwards traversal
uses its adjoint, with the same cost and no extra registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT Exterior.Batch RectangleSchedule RectangleSchedule.Geometry

variable {m b r q : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

structure Cache (m : ℕ) where
  vertex : YoungDiagram → Bits m

namespace Cache
variable (V : Cache m)

def read (i : ℕ) (x : g.Cut a cs) : Bits m :=
  if i = 0 then fun _ => false else V.vertex (x.shape i)

def label (b i : ℕ) (x : g.Cut a cs) : Bits (Site.fullSize b m) :=
  Fin.append (V.read i x) (Fin.append (Store.code b (bitReserve b) x) (fun _ => false))

def record (b i : ℕ) (x : g.Cut a cs → ℂ) :=
  ∑ j, x j • ket (V.label b i j)

theorem home (b : ℕ) (x : g.Cut a cs → ℂ) :
    V.record b 0 x = recorded b m x := by
  simp only [record,label,read,if_true,recorded,pad,ket]

end Cache

structure EdgeWord (V : Cache m) (b r q : ℕ) (g : Geometry) where
  word : ∀ {a cs}, Ready r q a cs → ℕ → Circuit (Site.fullSize b m)
  step : ∀ {a cs} (av : Ready r q a cs) (i : ℕ), i < r+q → ∀ x : g.Cut a cs,
    eval (word av i) (ket (V.label b i x)) = ket (V.label b (i+1) x)

namespace EdgeWord
variable {V : Cache m} (E : EdgeWord V b r q g) (av : Ready r q a cs)

def Bounded (H : ℕ) := ∀ {a cs} (ready : Ready r q a cs) (i : ℕ), i < r+q →
  (E.word ready i).length ≤ H

def right (i : ℕ) : ℕ → Circuit (Site.fullSize b m)
  | 0 => []
  | k+1 => right i k ++ E.word av (i+k)

theorem right_at (i k : ℕ) (fit : i+k ≤ r+q) (x : g.Cut a cs) :
    eval (E.right av i k) (ket (V.label b i x)) = ket (V.label b (i+k) x) := by
  induction k with
  | zero => simp [right]
  | succ k ih =>
    rw [right,eval_append,ih (by omega),E.step av (i+k) (by omega)]
    rfl

theorem right_cost {H : ℕ} (h : E.Bounded H) (i k : ℕ) (fit : i+k ≤ r+q) :
    (E.right av i k).length ≤ k*H := by
  induction k with
  | zero => simp [right]
  | succ k ih =>
    rw [right,List.length_append,Nat.succ_mul]
    exact Nat.add_le_add (ih (by omega)) (h av (i+k) (by omega))

def move (i j : ℕ) : Circuit (Site.fullSize b m) :=
  if i ≤ j then E.right av i (j-i) else reverse (E.right av j (i-j))

theorem move_at (i j : ℕ) (hi : i ≤ r+q) (hj : j ≤ r+q) (x : g.Cut a cs) :
    eval (E.move av i j) (ket (V.label b i x)) = ket (V.label b j x) := by
  rw [move]
  split
  · rw [E.right_at av _ _ (by omega),Nat.add_sub_of_le (by omega)]
  · rw [eval_reverse]
    apply (eval (E.right av j (i-j))).injective
    rw [LinearIsometryEquiv.apply_symm_apply,E.right_at av _ _ (by omega),
      Nat.add_sub_of_le (by omega)]

theorem transport (i j : ℕ) (hi : i ≤ r+q) (hj : j ≤ r+q) (x : g.Cut a cs → ℂ) :
    eval (E.move av i j) (V.record b i x) = V.record b j x := by
  simp only [Cache.record,map_sum,map_smul,E.move_at av i j hi hj]

theorem price {H : ℕ} (h : E.Bounded H) (i j : ℕ) (hi : i ≤ r+q) (hj : j ≤ r+q) :
    (E.move av i j).length ≤ ((i-j)+(j-i))*H := by
  rw [move]
  split
  · rw [Nat.sub_eq_zero_of_le (show i ≤ j by omega),zero_add]
    exact E.right_cost av h _ _ (by omega)
  · rw [reverse_length,Nat.sub_eq_zero_of_le (show j ≤ i by omega),add_zero]
    exact E.right_cost av h _ _ (by omega)

end EdgeWord
end Fourier.Staircase.Sweep.Mobile
