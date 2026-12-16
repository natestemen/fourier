import Fourier.FmmRack

/-!
# Presence of a raw source and nonempty descriptor blocks

A source key is checked by exact comparison, independently of the
rectangle-key gather. Thus even a malformed raw word colliding with
a valid rectangle key is rejected. On an occupied key the same test
is a zero-test on a strictly positive rounded mass.
-/

namespace Fourier.Fmm
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare
open ExteriorAngles
namespace Rect.Bank
variable {n k h d b : ℕ} {Z : Type*} [Fintype Z]
  {B : Bank n k h d b} {x : Bits n} {pos : Z ↪ Fin (2^h)}
  {label : Z ↪ Bits (d+1)} {mass : Z → ℕ}

def search (B : Bank n k h d b) (r : Fin (2^h) → Word (d+1) (n+k)) :
    Gather.Bank n k h (d+1) b := {B.toBank with request := r}

variable (p : B.Packed x pos label mass) (r : Fin (2^h) → Word (d+1) (n+k)) (i : Fin (2^h))

include p in
theorem Packed.search :
    (B.search r).result.number x (Gather.ask i) =
      (∑ z : Z, if label z = B.tape.values x ∘ r i then mass z else 0) % 2^b := by
  refine ((B.search r).query x p.zero p.one i).trans (congrArg (· % 2^b) ?_)
  symm
  refine Fintype.sum_of_injective pos pos.injective _ _ ?_ ?_
  · intro j hj; simp [Bank.search,p.empty j hj]
  · intro z; simp [Bank.search,p.source,p.weight]

include p in
theorem Packed.found (z : Z) (hit : B.tape.values x ∘ r i = label z) :
    (B.search r).result.number x (Gather.ask i) = mass z := by
  have lt : mass z < 2^b := by rw [←p.weight]; exact value_lt _
  rw [p.search,hit]
  rw [Finset.sum_eq_single z]
  · rw [if_pos rfl,Nat.mod_eq_of_lt lt]
  · intro u _ ne; exact if_neg (label.injective.ne ne)
  · simp

include p in
theorem Packed.absent (off : ∀ z, B.tape.values x ∘ r i ≠ label z) :
    (B.search r).result.number x (Gather.ask i) = 0 := by
  rw [p.search]
  simp [fun z => (off z).symm]

end Rect.Bank

noncomputable section
theorem integer_pos {a : Plan} {x : ℝ} {u : ℕ}
    (h : Rel (a.u/16) x (decode a u)) : 0 < u ↔ 0 < x := by
  have hu := a.unit_small
  have hu' : 0 ≤ a.u := tol_nonneg _
  have hc : 0 < decode a u ↔ 0 < u := by
    rw [decode,div_pos_iff_of_pos_right (by positivity)]
    exact Nat.cast_pos
  rw [←hc]
  constructor
  · intro y
    exact pos_of_mul_pos_right (y.trans_le h.interval.2) (by linarith)
  · intro y
    exact (mul_pos (by linarith) y).trans_le h.interval.1

namespace Strict
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

theorem row_positive (i : X) : 0 < S.rowWord i :=
  (integer_pos (S.rowWord_spec i)).mpr (pow_pos (S.a_pos i) _)

theorem col_positive (j : Option Y) : 0 < S.colWord j :=
  (integer_pos (S.colWord_spec j)).mpr (pow_pos (S.geom.posB j) _)

end Strict

namespace Tree.Table
variable {a : Plan} {n m : ℕ} {Z : Type*} [Fintype Z] {T : Tree n m Z} (b : Table a T)

theorem root_positive (x : Bits n) (i : Fin m) (last : i.val+1 = m) :
    0 < b.total i x ↔ 0 < T.mass m x := by
  have er := selected a (T.weight x) (b.value x) (b.relative x) (T.node (i.val+1) x)
  rw [total,last,Tree.mass]
  rw [last] at er
  exact integer_pos er

end Tree.Table
end
end Fourier.Fmm
