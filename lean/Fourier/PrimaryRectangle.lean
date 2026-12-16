import Fourier.PrimaryJoint

/-!
# Compressed horizontal panel in one earlier-tableau block

Two open rectangles, with the actual input lengths and their swapped
order, surround the grouped active subword circuit. The center copies
the old column chain and transports the bit table with its parity.
It acts once on the surviving row word, with no expansion to masks.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open Carrier.Circuit Layout

variable {n k q r s b : ℕ} {g h : Geometry} {xs ys : List ℕ}
  {P : Plan (n+k)} {B : Shape (n+k)} {D : YoungDiagram}

section Core
variable (src : Port g r q (n+k) n k) (dst : Port h s q (n+k) n k)
    (F : Colors n k (Fin q)) {L M : Fin (n+k) → Fin (n+k)}
    (G : Bands L P) (reorder : Reorder L M P.perm)

def rectangles (b : ℕ) (z : Label (n+k) → ℂ) :=
  dst.restore (F.write M (F.closed G reorder b (F.compress L (src.extract z))))

theorem rectangles_exact {T : Fill g.right} {U : Fill g.left}
    {V : Fill h.right} {W : Fill h.left} {z : Label (n+k) → ℂ}
    (input : Admits g r q T U z) (output : Admits h s q V W (Young.Cut.left P.perm z))
    (pos : Horizontal L z) (neg : F.Alternating z) (inc : Monotone M)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b) :
    rectangles src dst F G reorder b z = Young.Cut.left P.perm z := by
  rw [rectangles,src.extract_exact rfl input,Colors.closed_eq _ _ _ sch x y]
  apply dst.restore_exact rfl _ output
  exact F.cancel_compressed G reorder pos neg inc

end Core

theorem total_size (P : Plan (n+k)) (last : P.c = n+k)
    (size : D.card = P.a) (hx : xs.sum = P.x) (hy : ys.sum = P.y) :
    D.card + (xs ++ ys).sum = n+k := by
  rw [List.sum_append,hx,hy,size]
  have := P.ab
  have := P.bc
  unfold Plan.x Plan.y
  omega

theorem total_swapped (P : Plan (n+k)) (last : P.c = n+k)
    (size : D.card = P.a) (hx : xs.sum = P.x) (hy : ys.sum = P.y) :
    D.card + (ys ++ xs).sum = n+k := by
  rw [List.sum_append,Nat.add_comm ys.sum,← List.sum_append]
  exact total_size P last size hx hy

variable (V : Series (n+k) q) (start : V.cut 0 = n) (B : Shape (n+k))
  (P : Plan (n+k)) (last : P.c = n+k) (size : D.card = P.a)
  (hx : xs.sum = P.x) (hy : ys.sum = P.y)

def fixedPanel (b : ℕ) (v : Tableau B → ℂ) :=
  let first := port V start D (xs ++ ys) (total_size P last size hx hy)
  let second := swap_port D xs ys V start (total_swapped P last size hx hy)
  let f := anchor (V.D 0)
  unpack V B f (bypass (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl first second (bandsPlan xs ys) b (pack V B f v))

theorem fixedPanel_exact (tip : B.val = V.D q) (neg : ∀ i < q, V.sign i = .vertical)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    {u : Tableau B → ℂ} (T : Fill D) (base : Based T u)
    (signed : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    fixedPanel V start B P last size hx hy b u = young B P.perm u := by
  have moved := signed.exchange (young_law B) P hx hy
  have newBase := moved_based T P size.le base
  rw [← size] at signed moved
  have input := pack_admits V neg T base signed
  have output := pack_admits V neg T newBase moved
  rw [← pack_motion] at output
  have target := swap_admits V D xs ys output
  rw [fixedPanel,bypass_exact (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl (joint_exchanged V D xs ys)
    (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) _ _ P
    (joint_plan V D xs ys P size hx hy) size.le sch x y input target,
    pack_motion,unpack_pack _ _ _ tip (anchor_unit _)]

end Fourier.Primary
