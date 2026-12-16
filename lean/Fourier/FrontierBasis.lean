import Fourier.OrientedSectors
import Fourier.SignedRectangle

/-!
# Geometric bases at the public rectangle cuts

A cut stores a Young diagram at each vertex and one bit for each
unspent pair of opposite runs. Each run has a fixed total length.
Its strip together with its outstanding hits uses exactly that length.
We fix both outer endpoints and extend the vertex function constantly
after the terminal vertex, so every physical cut has a unique record.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule

open Edge Strip Young.StripSeed DiagramWindow

variable {r q : ℕ} {c : Cell} {cs : List Cell} {a b : Frontier}

theorem Adjacent.perm (step : Adjacent r c a b) : a.Perm b := by
  obtain ⟨p,s,_,rfl,rfl⟩ := step
  exact List.Perm.append_left _ (List.Perm.swap _ _ _)

theorem Route.perm (t : Route r a cs b) : a.Perm b := by
  induction t with
  | nil => exact List.Perm.refl _
  | cons step _ ih => exact step.perm.trans ih

theorem initial_nodup (r q : ℕ) : (initial r q).Nodup := by
  rw [initial, List.nodup_append]
  refine ⟨List.nodup_reverse.mpr (List.nodup_range.map (fun _ _ he => Edge.row.inj he)),
    List.nodup_range.map (fun _ _ he => Edge.col.inj he), ?_⟩
  intro x hx y hy eq
  subst y
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp (List.mem_reverse.mp hx)
  obtain ⟨j,_,he⟩ := List.mem_map.mp hy
  cases he

theorem Ready.nodup (ready : Ready r q a cs) : a.Nodup := by
  obtain ⟨_,_,path⟩ := ready
  exact path.perm.nodup_iff.mp (initial_nodup _ _)

/-- The two incident edges, with every other public position unaffected. -/
structure SwapAt (c : Cell) (a b : Frontier) (k : ℕ) : Prop where
  inside : k+1 < a.length
  length : a.length = b.length
  first : a[k]? = some (row c.1)
  second : a[k+1]? = some (col c.2)
  newFirst : b[k]? = some (col c.2)
  newSecond : b[k+1]? = some (row c.1)
  rest : ∀ j, j ≠ k → j ≠ k+1 → a[j]? = b[j]?
  unique : a.Nodup

theorem Ready.swapAt (ready : Ready r q a (c :: cs)) (step : Adjacent r c a b) :
    SwapAt c a b (vertex r c - 1) := by
  obtain ⟨pos,lt,h₁,h₂,h₃,h₄⟩ := step.positions
  have eq : vertex r c - 1 + 1 = vertex r c := by omega
  refine ⟨by omega, step.perm.length_eq, h₁, by rw [eq]; exact h₂, h₃,
    by rw [eq]; exact h₄, fun j hj hj' => step.spectator (by omega) (by omega), ready.nodup⟩

/-- Fixed active margins for the named runs. A run with no boxes has
margin zero, and all orientations are specified on physical diagrams. -/
structure Geometry where
  left : YoungDiagram
  right : YoungDiagram
  capacity : Edge → ℕ
  sign : Edge → Orientation

namespace Geometry

variable (g : Geometry)

def Opposite (r q : ℕ) : Prop :=
  ∀ i < r, ∀ j < q, g.sign (row i) = dualSign (g.sign (col j))

def hits (T : BitTable cs) : Edge → ℕ
  | row i => pending Prod.fst i T
  | col j => pending Prod.snd j T

/-- Rows go down to the valley, columns go up from it. The margin
equation uses addition and thus excludes overfull pending tables. -/
def Link (T : BitTable cs) (e : Edge) (X Y : YoungDiagram) : Prop :=
  match e with
  | row _ => Valid (g.sign e) Y X ∧ X.card + hits T e = Y.card + g.capacity e
  | col _ => Valid (g.sign e) X Y ∧ Y.card + hits T e = X.card + g.capacity e

structure Cut (a : Frontier) (cs : List Cell) where
  bits : BitTable cs
  shape : ℕ → YoungDiagram
  start : shape 0 = g.left
  finish : ∀ i, a.length ≤ i → shape i = g.right
  link : ∀ i e, a[i]? = some e → g.Link bits e (shape i) (shape (i+1))

abbrev basis : Bases := g.Cut

variable {g}

@[ext] theorem Cut.ext {x y : g.Cut a cs} (tb : x.bits = y.bits)
    (sh : x.shape = y.shape) : x = y := by
  cases x
  cases y
  congr


theorem size_le {X Y : YoungDiagram} (h : X ≤ Y) : X.card ≤ Y.card :=
  Finset.card_le_card (YoungDiagram.cells_subset_iff.mpr h)

theorem Link.fits {T : BitTable cs} {e : Edge} {X Y : YoungDiagram}
    (ok : g.Link T e X Y) : hits T e ≤ g.capacity e := by
  cases e <;> obtain ⟨v,he⟩ := ok <;> have := size_le v.le <;> omega

theorem Link.growth {T : BitTable cs} {e : Edge} {X Y : YoungDiagram}
    (ok : g.Link T e X Y) : Y.card ≤ X.card + g.capacity e := by
  cases e <;> obtain ⟨v,he⟩ := ok <;> have := size_le v.le <;> omega

/-- A common finite bound follows solely from the fixed left endpoint
and the public lengths. This also bounds records away from the route. -/
theorem Cut.bound (x : g.Cut a cs) (i : ℕ) (hi : i ≤ a.length) :
    (x.shape i).card ≤ g.left.card + i * ∑ e ∈ a.toFinset, g.capacity e := by
  induction i with
  | zero => simp [x.start]
  | succ i ih =>
    have he := List.getElem?_eq_getElem (show i < a.length from hi)
    have hh := (x.link i _ he).growth
    have hc : g.capacity a[i] ≤ ∑ e ∈ a.toFinset, g.capacity e :=
      Finset.single_le_sum (fun _ _ => Nat.zero_le _) (List.mem_toFinset.mpr (List.mem_of_getElem? he))
    rw [Nat.succ_mul]
    have := ih (by omega)
    omega

instance finiteCut (g : Geometry) (a : Frontier) (cs : List Cell) : Fintype (g.Cut a cs) := by
  let M := ∑ e ∈ a.toFinset, g.capacity e
  let B := g.left.card + a.length * M
  let code (x : g.Cut a cs) (i : Fin (a.length+1)) :
      Σ n : Fin (B+1), Contents.Shape n.val :=
    ⟨⟨(x.shape i.val).card, Nat.lt_succ_of_le ((x.bound _ (Nat.le_of_lt_succ i.isLt)).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right M (Nat.le_of_lt_succ i.isLt)) _))⟩,
      ⟨x.shape i.val,rfl⟩⟩
  refine Fintype.ofInjective (fun x => (x.bits,code x)) ?_
  intro x y eq
  apply Cut.ext (congrArg Prod.fst eq)
  funext i
  by_cases hi : i < a.length
  · have hc := congrFun (congrArg Prod.snd eq) (⟨i,by omega⟩ : Fin (a.length+1))
    exact congrArg (fun z : Σ n : Fin (B+1), Contents.Shape n.val => z.2.val) hc
  · rw [x.finish i (by omega), y.finish i (by omega)]

theorem hits_quiet (fresh : c ∉ cs) (T : BitTable (c :: cs)) (e : Edge)
    (hr : e ≠ row c.1) (hc : e ≠ col c.2) : hits T e = hits (expose fresh T).2 e := by
  cases e with
  | row i =>
    have ne : c.1 ≠ i := fun h => hr (congrArg row h.symm)
    simp [hits, pending_step Prod.fst i fresh T, ne]
  | col j =>
    have ne : c.2 ≠ j := fun h => hc (congrArg col h.symm)
    simp [hits, pending_step Prod.snd j fresh T, ne]

end Geometry

variable {k : ℕ}

theorem SwapAt.rest_edges (step : SwapAt c a b k) (i : ℕ) (e : Edge)
    (hi : i ≠ k) (hi' : i ≠ k+1) (he : a[i]? = some e) : e ≠ row c.1 ∧ e ≠ col c.2 := by
  obtain ⟨_,he⟩ := List.getElem?_eq_some_iff.mp he
  obtain ⟨_,hr⟩ := List.getElem?_eq_some_iff.mp step.first
  obtain ⟨_,hc⟩ := List.getElem?_eq_some_iff.mp step.second
  exact ⟨fun h => hi (step.unique.getElem_inj_iff.mp (he.trans (h.trans hr.symm))),
    fun h => hi' (step.unique.getElem_inj_iff.mp (he.trans (h.trans hc.symm)))⟩

end Fourier.RectangleSchedule
