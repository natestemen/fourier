import Fourier.StaircaseExchangeCut

/-!
# The two compressed open rectangles

An equality before the final inverse seed preparation is needed for
cleanup. Both directions are expressed using the actual ports, with
all earlier-tableau multiplicity coordinates still present.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.Inbound Geometry.EndSpace Edge
open Primary Carrier.Circuit

variable {v j s : ℕ} {g h : Geometry} {r q n k : ℕ} {Z : Plan r}

set_option exponentiation.threshold 8192 in
private theorem comparison (b : ℕ) : ∃ i, Layout.Schedule i ∧ b ≤ Layout.w i := by
  let i := b * Layout.M + (2^4096+1)
  have lower (x y : ℕ) : x < y + (x+1) := by omega
  have big : 2^4096 < i := lower (2^4096) (b*Layout.M)
  refine ⟨i, Layout.schedule (b := i) big,?_⟩
  exact (Nat.le_div_iff_mul_le (by decide : 0 < Layout.M)).mpr (Nat.le_add_right _ _)

variable (hl : g.left = h.left) (hr : g.right = h.right)
    (src : Port g r q (n+k) n k) (dst : Port h r q (n+k) n k)

def through (Z : Plan r) (v j s : ℕ) (u : Label (n+k) → ℂ) :=
  dst.emit (cut hl hr v j s Z (src.read u))

theorem through_exact (e : Exchanged g h Z q)
    (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
    (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)
    (P : Plan (n+k)) (same : RowPlan g Z P) (lo : h.right.card ≤ P.a)
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    {T : Fill g.right} {U : Fill g.left} {V : Fill h.right} {W : Fill h.left}
    {u : Label (n+k) → ℂ}
    (input : Admits g r q T U u) (output : Admits h r q V W (Young.Cut.left P.perm u)) :
    through hl hr src dst Z v j s u = Young.Cut.left P.perm u := by
  have hp : RowPlan g Z (portPlan P dst.first dst.count) := ⟨same.a,same.b,same.c⟩
  obtain ⟨b,sch,size⟩ := comparison (P.x+P.y)
  have cx := (Nat.le_add_right _ _).trans size
  have cy := (Nat.le_add_left _ _).trans size
  rw [through,cut_eq hl hr src.signs e hp stop cap sch cx cy]
  exact bypass_exact hl hr e hs ht vs vt src dst P same lo sch cx cy input output

variable {xs ys : List ℕ} {D : YoungDiagram}
    (V : Series (n+k) q) (start : V.cut 0 = n) (B : Shape (n+k))
    (P : Plan (n+k)) (last : P.c = n+k) (size : D.card = P.a)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)

def seeded (v j s : ℕ) (u : Tableau B → ℂ) :=
  let first := port V start D (xs ++ ys) (total_size P last size hx hy)
  let second := swap_port D xs ys V start (total_swapped P last size hx hy)
  through (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl first second (bandsPlan xs ys) v j s (pack V B (anchor (V.D 0)) u)

/-- The full auxiliary vector returns with its phase, independently
of the active matching and of the earlier filling. -/
theorem seed_returns (neg : ∀ i < q, V.sign i = .vertical)
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    {u : Tableau B → ℂ} (T : Fill D) (base : Based T u)
    (signed : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    seeded V start B P last size hx hy v j s u =
      pack V B (anchor (V.D 0)) (young B P.perm u) := by
  have moved := signed.exchange (young_law B) P hx hy
  have newBase := moved_based T P size.le base
  rw [← size] at signed moved
  have input := pack_admits V neg T base signed
  have output := pack_admits V neg T newBase moved
  rw [← pack_motion] at output
  have target := swap_admits V D xs ys output
  rw [seeded,through_exact (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl _ _ (joint_exchanged V D xs ys)
    (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) P
    (joint_plan V D xs ys P size hx hy) size.le stop cap input target,pack_motion]

end Fourier.Staircase.Exchange
