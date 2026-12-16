import Fourier.PrimaryVirtual

/-!
# Instantiating the exchange at the rounded endpoint

The split point is the actual cardinality of the rounded diagram.
Both that point and the pending multiplicity may vanish.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Contents Carrier.Circuit Layout RectangleSchedule.Geometry
variable {N l n k b : ℕ} {xs ys : List ℕ}

def atSize (eq : n+k = N) (V : Series N l) (start : V.cut 0 = n)
    (B : Shape N) (P : Plan N) (xs ys : List ℕ) (b : ℕ) (u : Tableau B → ℂ) :
    Tableau B → ℂ := by
  subst N
  exact splitHorizontal V start B (anchor (V.D 0)) P xs ys b u

theorem atSize_exact (eq : n+k = N) (V : Series N l) (start : V.cut 0 = n)
    (B : Shape N) (P : Plan N) (tip : B.val = V.D l)
    (neg : ∀ i < l, V.sign i = .vertical) (sch : Schedule b)
    (x : P.x ≤ w b) (y : P.y ≤ w b) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    atSize eq V start B P xs ys b u = young B P.perm u := by
  subst N
  exact splitHorizontal_exact V start B _ P tip neg (anchor_unit _) sch x y hx hy h

theorem cut_le (V : Series N l) : V.cut 0 ≤ N :=
  (V.mono (Nat.zero_le l) le_rfl).trans_eq V.final

def hh (B : Shape N) (P : Plan N) (xs ys : List ℕ) (b l : ℕ) (pos : 0 < l) :=
  let V := virtualSeries B l pos
  atSize (Nat.add_sub_of_le (cut_le V)) V rfl B P xs ys b

theorem hh_exact (B : Shape N) (P : Plan N) (pos : 0 < l) (sch : Schedule b)
    (x : P.x ≤ w b) (y : P.y ≤ w b) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    hh B P xs ys b l pos u = young B P.perm u :=
  atSize_exact _ _ _ _ _ (virtual_tip _ _) (virtual_neg _ _) sch x y hx hy h

end Fourier.Primary
