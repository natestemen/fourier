import Fourier.PrimaryVirtual
import Fourier.OpenEncoder

/-!
# Typed ports for the compressed open rectangle

The ambient size and the split sizes may have different arithmetic
presentations. Transport only the indices. On the signed sectors the
physical encoders and rectangular circuits implement the two suffix
maps exactly.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut Young.Cut.Panel Young.StripSeed RectangleSchedule
open RectangleSchedule.Edge RectangleSchedule.Geometry

variable {N n k r q : ℕ} {g : Geometry}

structure Admits (g : Geometry) (r q : ℕ) (T : Fill g.right) (U : Fill g.left)
    (z : Label N → ℂ) : Prop where
  base : ∀ l, z l ≠ 0 → Extends T l.2.1 ∧ Extends U l.2.2
  rows : ∀ a < r, ∀ i j : Fin N, rowRank g a ≤ i.val → j.val < rowRank g (a+1) →
    i.val+1 = j.val → Young.Cut.left (Equiv.swap i j) z = ((g.sign (row a)).phase : ℂ) • z
  cols : ∀ a < q, ∀ i j : Fin N, g.rank a ≤ i.val → j.val < g.rank (a+1) →
    i.val+1 = j.val → Young.Cut.right (Equiv.swap i j) z = ((g.sign (col a)).phase : ℂ) • z

structure Port (g : Geometry) (r q N n k : ℕ) : Prop where
  signs : g.Opposite r q
  total : g.rank q = N
  first : g.rank 0 = n
  count : g.rest q 0 = k
  last : g.rank q = rowRank g r

def Port.extract (p : Port g r q N n k) (z : Label N → ℂ) : Space n k := by
  obtain ⟨s,rfl,rfl,rfl,_⟩ := p
  exact EndSpace.backward s z

def Port.restore (p : Port g r q N n k) (f : Space n k) : Label N → ℂ := by
  obtain ⟨s,rfl,rfl,rfl,_⟩ := p
  exact EndSpace.compressed s f

variable {T : Fill g.right} {U : Fill g.left} {z : Label N → ℂ}

theorem Port.extract_exact (p : Port g r q N n k) (e : N = n+k)
    (h : Admits g r q T U z) : p.extract z = reverseAt e z := by
  obtain ⟨s,rfl,rfl,rfl,last⟩ := p
  exact EndSpace.inverse_signed s last (T := T) (U := U) (z := z) ⟨h.base,h.rows,h.cols⟩

theorem Port.restore_exact (p : Port g r q N n k) (e : N = n+k)
    (f : Space n k) (h : Admits g r q T U z) (eq : sweepAt e f = z) :
    p.restore f = z := by
  subst z
  obtain ⟨s,rfl,rfl,rfl,last⟩ := p
  exact EndSpace.forward_signed s last (T := T) (U := U) (f := f) ⟨h.base,h.rows,h.cols⟩

def joint (V : Series N q) (D : YoungDiagram) (xs : List ℕ) : Geometry where
  right := D
  left := V.D 0
  capacity
    | .row i => (xs[i]?).getD 0
    | .col j => V.amount j
  sign
    | .row _ => .horizontal
    | .col _ => .vertical

theorem joint_col (V : Series N q) (D : YoungDiagram) (xs : List ℕ) {i : ℕ} (hi : i ≤ q) :
    (joint V D xs).rank i = V.cut i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Geometry.rank,ih (by omega)]
    exact (V.growth ⟨i,hi⟩).symm

theorem joint_row (V : Series N q) (D : YoungDiagram) (xs : List ℕ)
    {i : ℕ} (hi : i ≤ xs.length) :
    rowRank (joint V D xs) i = D.card + (xs.take i).sum := by
  induction i with
  | zero => simp [rowRank,joint]
  | succ i ih =>
    rw [rowRank,ih (by omega),List.take_succ_eq_append_getElem hi,List.sum_append,
      List.sum_singleton,← Nat.add_assoc]
    simp only [joint,List.getElem?_eq_getElem hi,Option.getD_some]

theorem port (V : Series (n+k) q) (start : V.cut 0 = n) (D : YoungDiagram)
    (xs : List ℕ) (total : D.card + xs.sum = n+k) :
    Port (joint V D xs) xs.length q (n+k) n k := by
  have tip := (joint_col V D xs (le_refl q)).trans V.final
  have first : (joint V D xs).rank 0 = n := start
  refine ⟨fun _ _ _ _ => rfl,tip,first,?_,?_⟩
  · rw [rest,tip,first,Nat.add_sub_cancel_left]
  · rw [joint_row V D xs le_rfl,List.take_length,total,tip]

end Fourier.Primary
