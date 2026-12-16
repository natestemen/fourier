import Fourier.PermutationLabels
import Fourier.CutSlots

/-!
# Public binary fields for sparse coordinates

The zero pair denotes an empty slot. All live coordinates fit in
the same width, even on branches smaller than the public cap.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
open CliffordT Layout

variable {n m k l : ℕ}

theorem pieces {x y : Bits m} {u v : Bits k} (eq : Fin.append x u = Fin.append y v) :
    x = y ∧ u = v := by
  constructor
  · exact funext fun i => by simpa only [Fin.append_left] using congrFun eq (i.castAdd k)
  · exact funext fun i => by simpa only [Fin.append_right] using congrFun eq (i.natAdd m)

def fields (w : Fin m → Bits k) : Bits (m*k) :=
  fun i => w (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

theorem field_at (w : Fin m → Bits k) (i : Fin m) (j : Fin k) :
    fields w (finProdFinEquiv (i,j)) = w i j := by
  simp [fields]

theorem fields_inj : Function.Injective (fields (m := m) (k := k)) := by
  intro x y eq
  funext i j
  rw [← field_at x,← field_at y,eq]

def number (n v : ℕ) := Digit.binary (sizeBits n) v

theorem number_inj (hm : m ≤ n) (hk : k ≤ n) (eq : number n m = number n k) : m = k := by
  have hi : n < 2^sizeBits n := by
    unfold sizeBits
    rw [pow_add]
    have := ceilLog_cover (n+1)
    omega
  unfold number at eq
  exact (Digit.binary_value _ _ (hm.trans_lt hi)).symm.trans
    ((congrArg Boolean.Compare.value eq).trans (Digit.binary_value _ _ (hk.trans_lt hi)))

def pair (n : ℕ) (p : Cell) : Bits (sizeBits n + sizeBits n) :=
  Fin.append (number n p.1) (number n p.2)

def Fits (n : ℕ) (p : Cell) := p.1 ≤ n ∧ p.2 ≤ n

theorem pair_inj {p q : Cell} (hp : Fits n p) (hq : Fits n q) (e : pair n p = pair n q) :
    p = q := by
  obtain ⟨a,b⟩ := pieces e
  exact Prod.ext (number_inj hp.1 hq.1 a) (number_inj hp.2 hq.2 b)

def width (n k : ℕ) := k * (sizeBits n + sizeBits n)

def array (n k : ℕ) (x : Fin m → Cell) : Bits (width n k) :=
  fields fun i : Fin k => pair n (if h : i.val < m then x ⟨i.val,h⟩ else (0,0))

theorem array_inj (fit : m ≤ k) {x y : Fin m → Cell}
    (hx : ∀ i, Fits n (x i)) (hy : ∀ i, Fits n (y i))
    (e : array n k x = array n k y) : x = y := by
  funext i
  apply pair_inj (hx i) (hy i)
  have at_i := congrFun (fields_inj e) (i.castLE fit)
  simpa only [Fin.val_castLE,dif_pos i.isLt] using at_i

end Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
