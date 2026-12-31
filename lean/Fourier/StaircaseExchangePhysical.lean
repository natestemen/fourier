import Fourier.StaircaseExchangePending
import Fourier.StaircaseExchangeRectangle

/-!
# Inserting the physical register operation into the rectangular cut

For a full two-group plan the pending factor can be replaced by the
same Clifford circuit on both exterior rectangles. Its input and output
encodings have the same public capacity. The weak and strict masks are
unchanged by this replacement.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.Inbound Geometry.EndSpace Edge
open Primary Carrier.Circuit

variable {g h : Geometry} {r q n k : ℕ}

def physicalCoefficient (hl : g.left = h.left) (v j s c : ℕ) (Z : Plan r)
    (x : g.OpenInput r q) (y : h.OpenInput r q) :=
  if identical x y then
    Pending.matrix c q Z x.bits y.bits * rowKernel x y hl (subword _ v j s) Z
  else 0

variable (hl : g.left = h.left) (hr : g.right = h.right)

def physicalCut (v j s c : ℕ) (Z : Plan r) (u : g.Ends × g.OpenInput r q → ℂ)
    (a : h.Ends × h.OpenInput r q) :=
  ∑ x, u (Packet.ends hl.symm hr.symm a.1,x) * physicalCoefficient hl v j s c Z x a.2

theorem physicalCoefficient_eq (v j s c : ℕ) (Z : Plan r)
    (first : Z.a = 0) (last : Z.c = r) (lcap : Z.b ≤ c) (rcap : r-Z.b ≤ c)
    (x : g.OpenInput r q) (y : h.OpenInput r q) :
    physicalCoefficient hl v j s c Z x y = coefficient hl v j s Z x y := by
  rw [physicalCoefficient,coefficient,Pending.matrix_entry Z _ _ first last lcap rcap]
  split_ifs <;> simp_all [hitPhase]

theorem physicalCut_eq (v j s c : ℕ) (Z : Plan r)
    (first : Z.a = 0) (last : Z.c = r) (lcap : Z.b ≤ c) (rcap : r-Z.b ≤ c)
    (u : g.Ends × g.OpenInput r q → ℂ) :
    physicalCut hl hr v j s c Z u = cut hl hr v j s Z u := by
  funext a
  simp only [physicalCut,cut,physicalCoefficient_eq hl v j s c Z first last lcap rcap]

variable {xs ys : List ℕ} {D : YoungDiagram}
    (V : Series (n+k) q) (start : V.cut 0 = n) (B : Shape (n+k))
    (P : Plan (n+k)) (last : P.c = n+k) (size : D.card = P.a)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)

def physicalSeed (v j s c : ℕ) (u : Tableau B → ℂ) :=
  let first := port V start D (xs ++ ys) (total_size P last size hx hy)
  let second := swap_port D xs ys V start (total_swapped P last size hx hy)
  second.emit (physicalCut (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl v j s c (bandsPlan xs ys) (first.read (pack V B (anchor (V.D 0)) u)))

theorem physicalSeed_eq (v j s c : ℕ) (lcap : xs.length ≤ c) (rcap : ys.length ≤ c)
    (u : Tableau B → ℂ) :
    physicalSeed V start B P last size hx hy v j s c u =
      seeded V start B P last size hx hy v j s u := by
  rw [physicalSeed,seeded,through,physicalCut_eq _ _ _ _ _ _ (bandsPlan xs ys) rfl rfl lcap
    (by simpa [bandsPlan])]

theorem physicalSeed_returns {v j s c : ℕ} (lcap : xs.length ≤ c) (rcap : ys.length ≤ c)
    (neg : ∀ i < q, V.sign i = .vertical)
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    {u : Tableau B → ℂ} (T : Fill D) (base : Based T u)
    (signed : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    physicalSeed V start B P last size hx hy v j s c u =
      pack V B (anchor (V.D 0)) (young B P.perm u) := by
  rw [physicalSeed_eq V start B P last size hx hy v j s c lcap rcap]
  exact seed_returns V start B P last size hx hy neg stop cap T base signed

end Fourier.Staircase.Exchange
