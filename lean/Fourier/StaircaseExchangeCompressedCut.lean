import Fourier.StaircaseExchangeCompressedRun
import Fourier.StaircaseExchangeCutBudget

/-!
# The compressed action at the virtual cut

The rank and chunk capacities of the active exchange come directly
from the parent. The row action is run on the two active lists, whose
lengths may depend coherently on the pending matching. The product
with the pending matrix uses the fixed, separately padded banks.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Compressed
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.Inbound Geometry.EndSpace Edge
open Primary Carrier.Circuit

variable {g h : Geometry} {r q n k b x m : ℕ}

def subword (L : YoungDiagram) (b x : ℕ) : Operation L :=
  fun A z => ordinary (⟨L,rfl⟩ : Shape L.card) A b x z (Reading.Bank.blank _)

theorem subword_eq {L : YoungDiagram} {A : Plan L.card}
    (hx : x ≤ b) (big : M ≤ b) (inside : Within x b A) :
    subword L b x A = Exchange.subword L (blockWidth b) (chunks b) (bands b) A := by
  funext u
  rw [subword,Exchange.subword,ordinary_eq hx big inside]

variable (hl : g.left = h.left) (hr : g.right = h.right)

def coefficient (b x c : ℕ) (Z : Plan r) (u : g.OpenInput r q) (w : h.OpenInput r q) :=
  if identical u w then
    Pending.matrix c q Z u.bits w.bits * rowKernel u w hl (subword _ b x) Z
  else 0

def cut (b x c : ℕ) (Z : Plan r) (u : g.Ends × g.OpenInput r q → ℂ)
    (a : h.Ends × h.OpenInput r q) :=
  ∑ y, u (Packet.ends hl.symm hr.symm a.1,y) * coefficient hl b x c Z y a.2

theorem cut_eq (hx : x ≤ b) (big : M ≤ b)
    (src : g.Opposite r q) {Z : Plan r} (e : Exchanged g h Z q)
    {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)
    (inside : Within x b P) (c : ℕ) (u : g.Ends × g.OpenInput r q → ℂ) :
    cut hl hr b x c Z u = physicalCut hl hr (blockWidth b) (chunks b) (bands b) c Z u := by
  funext a
  rw [cut,physicalCut]
  refine Finset.sum_congr rfl fun y _ => ?_
  have fit := Within.active src y e hl plan inside
  rw [coefficient,physicalCoefficient,rowKernel,rowKernel,subword_eq hx big fit]

variable {xs ys : List ℕ} {D : YoungDiagram} (V : Series (n+k) q) (start : V.cut 0 = n)
    (B : Shape (n+k)) (P : Plan (n+k)) (last : P.c = n+k) (size : D.card = P.a)
    (left : xs.sum = P.x) (right : ys.sum = P.y)

def seeded (b x m : ℕ) (u : Tableau B → ℂ) :=
  let first := port V start D (xs ++ ys) (total_size P last size left right)
  let second := swap_port D xs ys V start (total_swapped P last size left right)
  second.emit (cut (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
    rfl rfl b x (Exchange.slots b m) (bandsPlan xs ys)
      (first.read (pack V B (anchor (V.D 0)) u)))

theorem seeded_eq (hx : x ≤ b) (big : M ≤ b) (inside : Within x b P)
    (lcap : xs.length ≤ Exchange.slots b m) (rcap : ys.length ≤ Exchange.slots b m)
    (u : Tableau B → ℂ) :
    seeded V start B P last size left right b x m u =
      Exchange.seeded V start B P last size left right (blockWidth b) (chunks b) (bands b) u := by
  let first := port V start D (xs ++ ys) (total_size P last size left right)
  let second := swap_port D xs ys V start (total_swapped P last size left right)
  let T := portPlan P second.first second.count
  have same := joint_plan V D xs ys P size left right
  have hp : RowPlan (joint V D (xs ++ ys)) (bandsPlan xs ys) T := ⟨same.a,same.b,same.c⟩
  rw [← physicalSeed_eq V start B P last size left right _ _ _ _ lcap rcap,
    seeded,physicalSeed,cut_eq (g := joint V D (xs ++ ys)) (h := joint V D (ys ++ xs))
      rfl rfl hx big first.signs (joint_exchanged V D xs ys) hp inside]

end Fourier.Staircase.Exchange.Compressed
