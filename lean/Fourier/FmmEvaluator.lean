import Fourier.FmmResidues

/-!
# Executable rational evaluator for the mass table

The program takes just the two integer coordinate lists and public
widths. It needs no real numbers, logarithms, live residue values, or
orthogonality witnesses. The comparison theorem identifies its integer
outputs with the ones used by the launch arithmetic.
-/

namespace Fourier.Fmm.Evaluator
open FiniteExterior Finset

def odd (p : ℕ) (x : ℚ) := 2 * ∑ i ∈ range p, x ^ (2*i+1) / (2*i+1)

def center (p r : ℕ) (c : ℤ) :=
  ((r:ℚ)-1) * odd p (1/3) + odd p ((|(c:ℚ)| - 2^r) / (|(c:ℚ)| + 2^r))

def down (p : ℕ) (x : ℚ) : ℚ := (⌊x*2^p⌋:ℚ) / 2^p
def nearest (p : ℕ) (x : ℚ) := down p (x + 1/2^(p+1))
def taylor (p : ℕ) (x : ℚ) := ∑ i ∈ range (16*p), x^i / i.factorial

variable {X Y : Type*} (x : X → ℕ) (y : Y → ℕ)

def point := Sum.elim x y
def charge : X ⊕ Y → ℤ := Sum.elim (fun _ => -1) (fun _ => 1)

variable [Fintype X] [Fintype Y] (a : Plan)

def support (b : Band a.d) (z : ℕ) :=
  univ.filter (fun i => b.Link z (point x y i))

def moment (b : Band a.d) (z r : ℕ) : ℤ :=
  ∑ i ∈ support x y a b z, charge i * b.localOffset (point x y i) ^ r

/-- The only access to a source set is via its p+1 integer moments. -/
def series (p : ℕ) (c : ℤ) (r : ℕ) (M : ℕ → ℤ) : ℚ :=
  M 0 * center p r c - ∑ k ∈ range p, ((M (k+1):ℚ) / ((k+1:ℚ) * (c:ℚ)^(k+1)))

def logBox (b : Band a.d) (z : ℕ) :=
  down a.p (series a.p (b.center z) (b.bin z) (moment x y a b z))

def approximation (z : ℕ) (s : ℤ) :=
  nearest a.B (taylor a.p (s * ∑ b : Band a.d, logBox x y a b z))

def word (z : ℕ) (s : ℤ) :=
  ⌊approximation x y a z s * 2^a.B⌋.toNat

def rowWord (i : X) := word x y a (x i) 1
def colWord : Option Y → ℕ
  | none => 2^a.B
  | some j => word x y a (y j) (-1)

section Cast

theorem cast_odd (p : ℕ) (q : ℚ) : (odd p q:ℝ) = Moments.oddSeries p q := by
  unfold odd Moments.oddSeries
  push_cast
  rfl

theorem cast_center (p r : ℕ) (c : ℤ) : (center p r c:ℝ) = Moments.center p r c := by
  unfold center Moments.center Moments.ratio
  rw [Rat.cast_add,Rat.cast_mul,cast_odd,cast_odd]
  push_cast
  rfl

theorem cast_down (p : ℕ) (q : ℚ) : (down p q:ℝ) = Moments.down p q := by
  have eq : (q:ℝ)*2^p = ((q*2^p:ℚ):ℝ) := by push_cast; rfl
  rw [down,Moments.down,eq,Rat.floor_cast]
  push_cast
  rfl

theorem cast_nearest (p : ℕ) (q : ℚ) : (nearest p q:ℝ) = Moments.nearest p q := by
  rw [nearest,cast_down,Moments.nearest,tol]
  push_cast
  rfl

theorem cast_taylor (q : ℚ) : (taylor a.p q:ℝ) = a.taylor q := by
  unfold taylor Plan.taylor
  push_cast
  rfl

theorem cast_series (p r : ℕ) (c : ℤ) (M : ℕ → ℤ) :
    (series p c r M:ℝ) = (M 0:ℝ) * Moments.center p r c -
      ∑ k ∈ range p, ((M (k+1):ℝ) / ((k+1:ℝ) * (c:ℝ)^(k+1))) := by
  rw [series,Rat.cast_sub,Rat.cast_mul,cast_center]
  push_cast
  rfl

end Cast

variable [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)

theorem cast_moment (b : Band a.d) (z r : ℕ) :
    (moment S.x S.y a b z r:ℝ) = (S.cloud.boxData z b).moment r := by
  unfold moment Moments.Box.moment
  rw [Int.cast_sum]
  apply sum_congr rfl
  intro i _
  rw [Int.cast_mul,Int.cast_pow]
  cases i <;> simp [Cloud.boxData,Strict.cloud,point,charge]

theorem cast_box (b : Band a.d) (z : ℕ) :
    (logBox S.x S.y a b z:ℝ) = (S.cloud.boxData z b).approxLog := by
  rw [logBox,cast_down,cast_series,Moments.Box.approxLog,Moments.Box.polynomial]
  simp only [cast_moment]
  rfl

theorem cast_approximation (z : ℕ) (s : ℤ) :
    (approximation S.x S.y a z s:ℝ) = S.cloud.approximate z s := by
  rw [approximation,cast_nearest,cast_taylor,Rat.cast_mul,Rat.cast_intCast,Rat.cast_sum]
  simp only [cast_box]
  rfl

theorem word_eq (z : ℕ) (s : ℤ) :
    word S.x S.y a z s = ⌊S.cloud.approximate z s * 2^a.B⌋₊ := by
  rw [word,←cast_approximation]
  have e : (approximation S.x S.y a z s:ℝ) * 2^a.B =
      ((approximation S.x S.y a z s * 2^a.B:ℚ):ℝ) := by push_cast; rfl
  rw [e,←Int.floor_toNat,Rat.floor_cast]

theorem row_eq (i : X) : rowWord S.x S.y a i = S.rowWord i := by
  rw [rowWord,word_eq,Int.cast_one,Strict.rowWord]

theorem col_eq (j : Option Y) : colWord S.x S.y a j = S.colWord j := by
  cases j with
  | none => rfl
  | some j => rw [colWord,word_eq,Int.cast_neg,Int.cast_one,Strict.colWord]

end Fourier.Fmm.Evaluator
