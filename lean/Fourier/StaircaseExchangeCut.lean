import Fourier.StaircaseExchangeExecute
import Fourier.PrimaryBoardBounds

/-!
# A single ordinary exchange on the active subwords

This is the middle map between the two open rectangles. The old chain
and both endpoint fillings are spectators. The pending bits follow the
physical columns with their joint parity. The remaining Young action
uses the same block capacity v and the same public rank count j as
the primary exchange. It has no same-sign jobs.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Exchange
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.Inbound Geometry.EndSpace
open Edge Carrier.Circuit Contents.Reading.Bank

variable {v j s : ℕ} {g h : Geometry} {r q : ℕ} {Z : Plan r}

def ordinary {N : ℕ} (B : Shape N) (P : Plan N) (v j s : ℕ) :=
  ranked B P v j (noTie B) 0 ordinaryRule (secondary s)

theorem ordinary_clean {N : ℕ} {B : Shape N} {P : Plan N}
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j) (u : Tableau B → ℂ) :
    ordinary B P v j s u = put (Reading.Bank.blank _) (young B P.perm u) :=
  ranked_clean cap (secondary_regular s) (by rw [secondary_keys,stop])
    (no_need (no_secondary s j) B _) 0 u

def subword (L : YoungDiagram) (v j s : ℕ) : Operation L :=
  fun A z => ordinary (⟨L,rfl⟩ : Shape L.card) A v j s z (Reading.Bank.blank _)

theorem subword_eq {L : YoungDiagram} {A : Plan L.card} (stop : s = ranks v)
    (fit : A.x + A.y ≤ v*j) : subword L v j s A = ideal L A := by
  funext z
  rw [subword,ordinary_clean stop fit,put,if_pos rfl]
  rfl

variable (hl : g.left = h.left) (hr : g.right = h.right)

def coefficient (v j s : ℕ) (Z : Plan r) (x : g.OpenInput r q) (y : h.OpenInput r q) :=
  if identical x y ∧ Transit Z x.bits y.bits 0 q then
    (-1 : ℂ)^(∑ i ∈ Finset.Ico 0 q, pairHits Z x.bits i) *
      rowKernel x y hl (subword _ v j s) Z
  else 0

def cut (v j s : ℕ) (Z : Plan r) (u : g.Ends × g.OpenInput r q → ℂ)
    (a : h.Ends × h.OpenInput r q) :=
  ∑ x, u (Packet.ends hl.symm hr.symm a.1,x) * coefficient hl v j s Z x a.2

theorem coefficient_eq (v j s : ℕ) (Z : Plan r) (x : g.OpenInput r q) (y : h.OpenInput r q) :
    coefficient hl v j s Z x y = stripped x y hl (subword _ v j s) Z := by
  rw [coefficient,stripped,charge,hitPhase]
  split_ifs <;> simp_all

theorem coefficient_zero (x : g.OpenInput r q) (y : h.OpenInput r q)
    (off : ¬identical x y ∨ ¬Transit Z x.bits y.bits 0 q) :
    coefficient hl v j s Z x y = 0 :=
  if_neg fun hh => off.elim (· hh.1) (· hh.2)

theorem coefficient_on (x : g.OpenInput r q) (y : h.OpenInput r q)
    (same : identical x y) (move : Transit Z x.bits y.bits 0 q) :
    coefficient hl v j s Z x y =
      (-1 : ℂ)^(∑ i ∈ Finset.Ico 0 q, pairHits Z x.bits i) *
        rowKernel x y hl (subword _ v j s) Z := if_pos ⟨same,move⟩

variable (src : g.Opposite r q) (e : Exchanged g h Z q)
    {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)

include src e plan stop cap in
/-- The earlier implementation of the middle map is only used here
for its proved matrix identity. No sizing parameter from that
implementation occurs in the new circuit. -/
theorem cut_eq {b : ℕ} (sch : Layout.Schedule b)
    (cx : P.x ≤ Layout.w b) (cy : P.y ≤ Layout.w b) (u : g.Ends × g.OpenInput r q → ℂ) :
    cut hl hr v j s Z u = Primary.board hl hr Z b u := by
  funext a
  rw [cut,Primary.board]
  refine Finset.sum_congr rfl fun x _ => ?_
  obtain ⟨hx,hy⟩ := board_caps src x e hl plan
  have eq : subword h.left v j s (active x hl Z) = routed h.left b (active x hl Z) :=
    (subword_eq stop (by omega)).trans (routed_eq sch _ (hx.trans cx) (hy.trans cy)).symm
  rw [coefficient_eq,stripped,stripped,rowKernel,rowKernel,eq]

end Fourier.Staircase.Exchange
