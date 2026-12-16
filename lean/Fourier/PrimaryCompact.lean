import Fourier.PrimaryRectangle

/-!
# All earlier-tableau blocks at once

For the terminal interval given to the virtual panel, the port
rectangle has one row per real piece and one column per virtual
step. The witness of the fixed prefix is read from the output
path itself. The general nonterminal specification is retained
for callers that have not yet split off the trailing spectators.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Young.SignedInduction Contents Carrier.Circuit Layout
variable {n k q b : ℕ} {xs ys : List ℕ}
  (V : Series (n+k) q) (start : V.cut 0 = n) (B : Shape (n+k)) (P : Plan (n+k))

def terminal (last : P.c = n+k) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    (b : ℕ) (v : Tableau B → ℂ) (Y : Tableau B) :=
  let T := take Y (P.ab.trans (P.bc.trans P.fit))
  fixedPanel V start B P last T.1.property hx hy b (fixEarlier (normalize T.2) v) Y

theorem terminal_exact (tip : B.val = V.D q) (neg : ∀ i < q, V.sign i = .vertical)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (last : P.c = n+k) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (signed : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    terminal V start B P last hx hy b u = young B P.perm u := by
  funext Y
  have lo := P.ab.trans (P.bc.trans P.fit)
  let T := take Y lo
  exact (congrFun (fixedPanel_exact V start B P last T.1.property hx hy tip neg
    sch x y (normalize T.2) (fix_based _ _) (signed.fixed _ T.1.property.le)) Y).trans
    (read_earlier P Y u lo)

def compactHorizontal (xs ys : List ℕ) (b : ℕ) (u : Tableau B → ℂ) :=
  if ok : P.c = n+k ∧ xs.sum = P.x ∧ ys.sum = P.y then
    terminal V start B P ok.1 ok.2.1 ok.2.2 b u
  else splitHorizontal V start B (anchor (V.D 0)) P xs ys b u

theorem compact_terminal (last : P.c = n+k) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    (b : ℕ) (u : Tableau B → ℂ) :
    compactHorizontal V start B P xs ys b u = terminal V start B P last hx hy b u := by
  rw [compactHorizontal,dif_pos ⟨last,hx,hy⟩]

theorem compact_exact (tip : B.val = V.D q) (neg : ∀ i < q, V.sign i = .vertical)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (signed : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    compactHorizontal V start B P xs ys b u = young B P.perm u := by
  rw [compactHorizontal]
  split
  next ok => exact terminal_exact V start B P tip neg sch x y ok.1 hx hy signed
  next => exact splitHorizontal_exact V start B _ P tip neg (anchor_unit _) sch x y hx hy signed

end Fourier.Primary
