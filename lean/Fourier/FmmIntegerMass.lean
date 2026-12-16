import Fourier.FmmIntegerSeries

/-!
# An integer-only generator for the Cauchy masses

All descriptor and moment operations are finite, on integers. The two
division points are explicit. The first rounds the combined logarithm
of each matched box down. The second rounds the final mass to nearest,
with upward half ties. Intermediate negative values are not clipped.
-/

namespace Fourier.Fmm.Integer
open FiniteExterior Finset

def center (p r : ℕ) (c : ℤ) : Fraction :=
  ((odd p 1 3 (by decide)).times ((r:ℤ)-1)).plus
    (odd p (|c|-2^r) (|c|+2^r) (by have := abs_nonneg c; positivity))

def series (p r : ℕ) (c : ℤ) (hc : c ≠ 0) (M : ℕ → ℤ) : Fraction :=
  ((center p r c).times (M 0)).plus ((powers p c hc M).times (-1))

def round (p : ℕ) (q : Fraction) : ℤ :=
  (q.plus ⟨1,2^(p+1),by positivity⟩).units p

theorem center_value (p r : ℕ) (c : ℤ) :
    (center p r c).value = Evaluator.center p r c := by
  rw [center,Fraction.plus_value,Fraction.times_value,odd_value,odd_value,Evaluator.center]
  push_cast
  rfl

theorem series_value (p r : ℕ) (c : ℤ) (hc : c ≠ 0) (M : ℕ → ℤ) :
    (series p r c hc M).value = Evaluator.series p c r M := by
  rw [series,Fraction.plus_value,Fraction.times_value,Fraction.times_value,center_value,
    powers_value,Evaluator.series]
  push_cast
  ring

theorem round_eq (p : ℕ) (q : Fraction) :
    round p q = ⌊Evaluator.nearest p q.value * 2^p⌋ := by
  rw [round,Fraction.units_eq,Fraction.plus_value,Evaluator.nearest,Evaluator.down,
    div_mul_cancel₀ _ (by positivity),Int.floor_intCast]
  simp [Fraction.value]

variable {X Y : Type*} [Fintype X] [Fintype Y] (x : X → ℕ) (y : Y → ℕ) (a : Plan)

theorem center_ne (b : Band a.d) (z : ℕ) : b.center z ≠ 0 :=
  Int.natAbs_pos.mp (lt_of_lt_of_le (by decide : 0 < 2) (b.center_nat z).1)

def boxSeries (b : Band a.d) (z : ℕ) : Fraction :=
  series a.p (b.bin z) (b.center z) (center_ne a b z) (Evaluator.moment x y a b z)

def logWord (b : Band a.d) (z : ℕ) : ℤ := (boxSeries x y a b z).units a.p

def totalLog (z : ℕ) (s : ℤ) : ℤ := s * ∑ b : Band a.d, logWord x y a b z

def word (z : ℕ) (s : ℤ) : ℕ :=
  (round a.B (exponential a.p (totalLog x y a z s))).toNat

def row (i : X) := word x y a (x i) 1
def col : Option Y → ℕ
  | none => 2^a.B
  | some j => word x y a (y j) (-1)

theorem logWord_eq (b : Band a.d) (z : ℕ) :
    (logWord x y a b z:ℚ) / 2^a.p = Evaluator.logBox x y a b z := by
  rw [logWord,Fraction.units_eq,boxSeries,series_value,Evaluator.logBox,Evaluator.down]

theorem totalLog_eq (z : ℕ) (s : ℤ) :
    (totalLog x y a z s:ℚ) / 2^a.p = s * ∑ b : Band a.d, Evaluator.logBox x y a b z := by
  rw [totalLog,Int.cast_mul,Int.cast_sum,mul_div_assoc,sum_div]
  simp only [logWord_eq]

theorem word_eq (z : ℕ) (s : ℤ) : word x y a z s = Evaluator.word x y a z s := by
  rw [word,round_eq,exponential_value,totalLog_eq]
  rfl

variable [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)

theorem row_eq (i : X) : row S.x S.y a i = S.rowWord i := by
  rw [row,word_eq,←Evaluator.row_eq]
  rfl

theorem col_eq (j : Option Y) : col S.x S.y a j = S.colWord j := by
  rw [←Evaluator.col_eq]
  cases j with
  | none => rfl
  | some j => rw [col,word_eq]; rfl

theorem row_relative (i : X) :
    ExteriorAngles.Rel (a.u/16) (S.a i ^ 2) (decode a (row S.x S.y a i)) := by
  rw [row_eq]
  exact S.rowWord_spec i

theorem col_relative (j : Option Y) :
    ExteriorAngles.Rel (a.u/16) (S.geom.b j ^ 2) (decode a (col S.x S.y a j)) := by
  rw [col_eq]
  exact S.colWord_spec j

end Fourier.Fmm.Integer
