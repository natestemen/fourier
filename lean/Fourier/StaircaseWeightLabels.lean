import Fourier.StaircaseWeightAxes
import Fourier.StaircaseWeightSort

/-!
# The pivot determined by the actual saved diagrams

Each label uses its block's horizontal reference filling to recover the
dyadic row number. The output is independent of that reference filling.
Two full-width output actions undo the stable groupings. The ideal
calculation below still uses ordinary singleton sweeps in both regions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Contents Contents.Reading Young Carrier.Circuit Strip Bands

variable {n b : ℕ}

/-- The band containing a local label is independent of its current seed. -/
def which {k : ℕ} (A : Shape k) (i : ℕ) :=
  if h : i < k then (((seed .horizontal A).box ⟨i,h⟩).1 + 1).log2 else 0

theorem which_place {k : ℕ} (A : Shape k) (j : ℕ) (i : Fin (area A j)) :
    which A (place A j i).val = j := by
  rw [which,dif_pos (Fin.isLt _),Fin.eta]
  have h := reference .horizontal (first j) (width j) A i
  change (seed .horizontal A).box (place A j i) =
    raise j ((seed .horizontal (diagram A j)).box i) at h
  rw [h]
  let a := (seed .horizontal (diagram A j)).box i
  have inside : a ∈ Reading.block A j := ((seed .horizontal (diagram A j)).val i).property
  have hl : a.1 < 2^j := ((in_slice .horizontal (first j) (width j)).mp inside).1
  have pos : 0 < 2^j := by positivity
  change (a.1 + (2^j - 1) + 1).log2 = j
  apply Nat.le_antisymm
  · apply Nat.le_of_lt_succ
    rw [Nat.log2_lt (by omega),pow_succ]
    omega
  · rw [Nat.le_log2 (by omega)]
    omega

def loadKey (m : File n b) (p : Key b) (i : ℕ) :=
  match m p with
  | none => 0
  | some a => which a.1 i

def keyOf (m : File n b) (side : Bool) (i : Fin n) : ℕ :=
  if h : i.val / (b/M) < slots b then
    loadKey m (side,⟨i.val / (b/M),h⟩) (i.val % (b/M))
  else 0

def position (p : Key b) (j : Fin (count n p)) : Fin n :=
  ⟨p.2.val * (b/M) + j.val,by
    have := j.isLt
    unfold count at this
    omega⟩

theorem keyOf_position (m : File n b) (p : Key b)
    (a : Index (count n p)) (ha : m p = some a) (j : Fin (count n p)) :
    keyOf m p.1 (position p j) = which a.1 j.val := by
  have hj := j.isLt.trans_le (min_le_left (b/M) _)
  have pos : 0 < b/M := (Nat.zero_le _).trans_lt hj
  have div : (position p j).val / (b/M) = p.2.val := by
    rw [position]
    simp only [Nat.mul_comm p.2.val,Nat.mul_add_div pos,Nat.div_eq_of_lt hj,Nat.add_zero]
  have rem : (position p j).val % (b/M) = j.val := by
    rw [position]
    simp only [Nat.mul_comm p.2.val,Nat.mul_add_mod,Nat.mod_eq_of_lt hj]
  rw [keyOf,dif_pos (div.trans_lt p.2.isLt),rem]
  have ea : (p.1, ⟨(position p j).val / (b/M),div.trans_lt p.2.isLt⟩) = p :=
    Prod.ext rfl (Fin.ext div)
  rw [ea,loadKey,ha]

theorem keyOf_band (m : File n b) (p : Key b)
    (a : Index (count n p)) (ha : m p = some a) (j : ℕ) (i : Fin (area a.1 j)) :
    keyOf m p.1 (position p (place a.1 j i)) = j := by
  rw [keyOf_position m p a ha,which_place]

def branch (m : File n b) : Branch n := sorted (keyOf m false) (keyOf m true)

/-- The crossing decision is constant on the whole product of the two bands. -/
theorem hit (m : File n b) (x y : Fin (slots b))
    (a : Index (count n (false,x))) (c : Index (count n (true,y)))
    (ha : m (false,x) = some a) (hc : m (true,y) = some c)
    (j k : ℕ) (i : Fin (area a.1 j)) (l : Fin (area c.1 k)) :
    let u := position (n := n) (false,x) (place a.1 j i)
    let v := position (n := n) (true,y) (place c.1 k l)
    (((branch m).image u).val, ((branch m).domain v).val) ∈ (branch m).keys.before ↔ k < j := by
  dsimp only [branch]
  rw [sorted_first]
  exact iff_of_eq (congrArg₂ (· < ·) (keyOf_band m _ c hc k l) (keyOf_band m _ a ha j i))

/-- The exact two-region algorithm on ordinary singleton frontiers, including
shape-controlled stable relabeling, the ranked pivot and clean restoration. -/
theorem ordinary_fourier (b : ℕ) (s : Orientation) (v : GroupN n → ℂ) :
    run s (branch (b := b)) v = put (Contents.Reading.Bank.blank _) (fourier n v) :=
  run_eq s _ v

end Fourier.Staircase.Cut.Axes
