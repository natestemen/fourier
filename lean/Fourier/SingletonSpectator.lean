import Fourier.SingletonSkew

/-!
# Commuting a common-reach band past an exterior crossing

A band kernel reads only its old and new strings of diagrams. It may
rename the pending row endpoints. Every other vertex, including both
shared endpoints, is fixed. For a disjoint cell the two possible orders
of operations have unique intermediate labels and the same coefficient.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Function

structure BandKernel where
  lo : ℕ
  hi : ℕ
  rename : ℕ ≃ ℕ
  weight : (ℕ → YoungDiagram) → (ℕ → YoungDiagram) → ℂ

namespace BandKernel

variable {g : Geometry} {c : Cell} {cs : List Cell} {a b : Frontier} {k : ℕ}
    (D : BandKernel)

def view (x : ℕ → YoungDiagram) (i : ℕ) := if D.lo ≤ i ∧ i ≤ D.hi then x i else ⊥

def exterior (i : ℕ) := i ≤ D.lo ∨ D.hi ≤ i

def Mark (x y : BitTable cs) : Prop :=
  ∀ i j, booked x (i,j) = booked y (D.rename i,j)

structure Agree (x y : g.Cut a cs) : Prop where
  marks : D.Mark x.bits y.bits
  shape : ∀ i, D.exterior i → x.shape i = y.shape i

def coeff (y x : g.Cut a cs) : ℂ :=
  if D.Agree x y then D.weight (D.view y.shape) (D.view x.shape) else 0

def act (v : g.Cut a cs → ℂ) (y : g.Cut a cs) :=
  ∑ x, D.coeff y x * v x

structure Away (c : Cell) (t : ℕ) : Prop where
  fixed : D.rename c.1 = c.1
  apart : t < D.lo ∨ D.hi < t

theorem Away.adjacent {D : BandKernel} (far : D.Away c (k+1)) :
    D.exterior k ∧ D.exterior (k+1) ∧ D.exterior (k+2) := by
  have := far.apart
  unfold exterior
  omega

theorem Away.view {D : BandKernel} (far : D.Away c (k+1))
    {x y : ℕ → YoungDiagram} (h : ∀ i, i ≠ k+1 → x i = y i) : D.view x = D.view y := by
  funext i
  have := far.apart
  rw [BandKernel.view,BandKernel.view]
  split
  · exact h i (by omega)
  · rfl

variable {D}
theorem Mark.fixed {x y : BitTable cs} (h : D.Mark x y) {i : ℕ} (hi : D.rename i = i)
    (j : ℕ) : booked x (i,j) = booked y (i,j) := by
  simpa only [hi] using h i j

theorem Mark.pending_eq {x y : BitTable cs} (h : D.Mark x y) {i : ℕ} (hi : D.rename i = i) :
    pending Prod.fst i x = pending Prod.fst i y := by
  apply Finset.sum_congr rfl
  rintro ⟨l,j⟩ ht
  have hm := List.mem_toFinset.mp ht
  by_cases e : l = i
  · subst l
    simpa only [booked,dif_pos hm,true_and] using h.fixed hi j
  · simp [e]

theorem booked_at (fresh : c ∉ cs) (x : BitTable (c::cs)) :
    booked x c = if (expose fresh x).1 then 1 else 0 := by
  rw [booked,dif_pos List.mem_cons_self]
  rfl

theorem booked_rest (fresh : c ∉ cs) (x : BitTable (c::cs)) (t : Cell) (ne : t ≠ c) :
    booked (expose fresh x).2 t = booked x t := by
  by_cases ht : t ∈ cs
  · exact booked_tail fresh x ht
  · simp [booked,ht,ne]

theorem Mark.split (fresh : c ∉ cs) (fix : D.rename c.1 = c.1)
    {x y : BitTable (c::cs)} :
    D.Mark x y ↔ (expose fresh x).1 = (expose fresh y).1 ∧
      D.Mark (expose fresh x).2 (expose fresh y).2 := by
  have neq (i j : ℕ) (h : (i,j) ≠ c) : (D.rename i,j) ≠ c := by
    intro e
    exact h (Prod.ext (D.rename.injective ((congrArg Prod.fst e).trans fix.symm))
      (show j = c.2 from congrArg Prod.snd e))
  constructor
  · intro h
    constructor
    · have he := h.fixed fix c.2
      rw [Prod.mk.eta,booked_at fresh,booked_at fresh] at he
      split_ifs at he <;> simp_all only [Bool.not_eq_true]
    · intro i j
      by_cases e : (i,j) = c
      · have eq : (D.rename i,j) = c :=
          Prod.ext ((congrArg D.rename (congrArg Prod.fst e)).trans fix) (show j = c.2 from congrArg Prod.snd e)
        simp [e,eq,booked,fresh]
      · rw [booked_rest fresh x _ e,booked_rest fresh y _ (neq i j e),h]
  · rintro ⟨head,tail⟩ i j
    by_cases e : (i,j) = c
    · have eq : (D.rename i,j) = c :=
        Prod.ext ((congrArg D.rename (congrArg Prod.fst e)).trans fix) (show j = c.2 from congrArg Prod.snd e)
      rw [e,eq,booked_at fresh,booked_at fresh,head]
    · rw [← booked_rest fresh x _ e,← booked_rest fresh y _ (neq i j e),tail]

/-- What survives a single crossing. -/
structure Step (fresh : c ∉ cs) (k : ℕ) (x : g.Cut a (c::cs)) (y : g.Cut b cs) : Prop where
  tail : (expose fresh x.bits).2 = y.bits
  rest : ∀ i, i ≠ k+1 → x.shape i = y.shape i

structure Compatible (D : BandKernel) (fresh : c ∉ cs) (k : ℕ)
    (x : g.Cut a (c::cs)) (y : g.Cut b cs) : Prop where
  marks : D.Mark (expose fresh x.bits).2 y.bits
  shape : ∀ i, D.exterior i → i ≠ k+1 → x.shape i = y.shape i

variable {fresh : c ∉ cs} {x z : g.Cut a (c::cs)} {w y : g.Cut b cs}

theorem Compatible.of_left (h : D.Agree x z) (u : Step fresh k z y)
    (far : D.Away c (k+1)) : D.Compatible fresh k x y :=
  ⟨u.tail ▸ ((Mark.split fresh far.fixed).mp h.marks).2,
    fun i hi ne => (h.shape i hi).trans (u.rest i ne)⟩

theorem Compatible.of_right (u : Step fresh k x w) (h : D.Agree w y) :
    D.Compatible fresh k x y :=
  ⟨u.tail.symm ▸ h.marks,fun i hi ne => (u.rest i ne).trans (h.shape i hi)⟩

theorem left_unique (far : D.Away c (k+1)) {z' : g.Cut a (c::cs)}
    (h : D.Agree x z) (u : Step fresh k z y)
    (h' : D.Agree x z') (u' : Step fresh k z' y) : z = z' := by
  apply Cut.ext
  · apply (expose fresh).injective
    exact Prod.ext (((Mark.split fresh far.fixed).mp h.marks).1.symm.trans
      ((Mark.split fresh far.fixed).mp h'.marks).1) (u.tail.trans u'.tail.symm)
  · funext i
    by_cases e : i = k+1
    · subst i
      exact (h.shape _ far.adjacent.2.1).symm.trans (h'.shape _ far.adjacent.2.1)
    · exact (u.rest _ e).trans (u'.rest _ e).symm

theorem right_unique (far : D.Away c (k+1)) {w' : g.Cut b cs}
    (u : Step fresh k x w) (h : D.Agree w y)
    (u' : Step fresh k x w') (h' : D.Agree w' y) : w = w' := by
  apply Cut.ext (u.tail.symm.trans u'.tail)
  funext i
  by_cases e : i = k+1
  · subst i
    exact (h.shape _ far.adjacent.2.1).trans (h'.shape _ far.adjacent.2.1).symm
  · exact (u.rest _ e).symm.trans (u'.rest _ e)

variable (sw : SwapAt c a b k) (opp : g.sign (row c.1) = DiagramWindow.dualSign (g.sign (col c.2)))
    (far : D.Away c (k+1)) (h : D.Compatible fresh k x y)

include far h in
theorem Compatible.ends :
    x.shape k = y.shape k ∧ x.shape (k+2) = y.shape (k+2) ∧
    g.rowSize c (expose fresh x.bits).2 = g.rowSize c y.bits :=
  ⟨h.shape _ far.adjacent.1 (by omega),h.shape _ far.adjacent.2.2 (by omega),
    congrArg (g.capacity (row c.1) - ·) (h.marks.pending_eq far.fixed)⟩

include sw opp far h in
theorem Compatible.left :
    ∃ z, D.Agree x z ∧ Step fresh k z y := by
  let B := (expose fresh).symm ((expose fresh x.bits).1,y.bits)
  let F := update y.shape (k+1) (x.shape (k+1))
  have he : expose fresh B = ((expose fresh x.bits).1,y.bits) := Equiv.apply_symm_apply _ _
  have outside : g.Outside a k B F := by
    rw [outside_bits sw fresh,he]
    exact ((outside_frontier sw).mpr (y.outside k)).update sw.inside _
  have old := (input_iff opp fresh _ _ _ _).mp
    ⟨x.link k _ sw.first, x.link (k+1) _ sw.second⟩
  have new := (output_iff opp _ _ _ _).mp
    ⟨y.link k _ sw.newFirst, y.link (k+1) _ sw.newSecond⟩
  obtain ⟨l,r,ht⟩ := h.ends far
  have hz : g.Link B (row c.1) (F k) (F (k+1)) ∧
      g.Link B (col c.2) (F (k+1)) (F (k+2)) := by
    rw [input_iff opp fresh]
    simp only [F,he,update_self,update_of_ne (show k ≠ k+1 by omega),
      update_of_ne (show k+2 ≠ k+1 by omega)]
    rw [l,r,ht] at old
    exact ⟨new.1,old.2⟩
  let z := outside.fill sw.first sw.second hz
  have rZ (i : ℕ) (ne : i ≠ k+1) : z.shape i = y.shape i := update_of_ne ne _ _
  refine ⟨z,⟨(Mark.split fresh far.fixed).mpr ?_,?_⟩,congrArg Prod.snd he,rZ⟩
  · change (expose fresh x.bits).1 = (expose fresh B).1 ∧
      D.Mark (expose fresh x.bits).2 (expose fresh B).2
    rw [he]
    exact ⟨rfl,h.marks⟩
  · intro i ext
    by_cases e : i = k+1
    · subst i; symm; exact update_self _ _ _
    · exact (h.shape i ext e).trans (rZ i e).symm

include sw opp far h in
theorem Compatible.right :
    ∃ w, Step fresh k x w ∧ D.Agree w y := by
  let B := (expose fresh x.bits).2
  let F := update x.shape (k+1) (y.shape (k+1))
  have outside : g.Outside b k B F :=
    ((outside_frontier sw).mp ((outside_bits sw fresh _).mp (x.outside k))).update
      (sw.length ▸ sw.inside) _
  have old := (input_iff opp fresh _ _ _ _).mp
    ⟨x.link k _ sw.first, x.link (k+1) _ sw.second⟩
  have new := (output_iff opp _ _ _ _).mp
    ⟨y.link k _ sw.newFirst, y.link (k+1) _ sw.newSecond⟩
  obtain ⟨l,r,ht⟩ := h.ends far
  have hw : g.Link B (col c.2) (F k) (F (k+1)) ∧
      g.Link B (row c.1) (F (k+1)) (F (k+2)) := by
    rw [output_iff opp]
    simp only [F,B,update_self,update_of_ne (show k ≠ k+1 by omega),
      update_of_ne (show k+2 ≠ k+1 by omega)]
    rw [← l,← r,← ht] at new
    exact ⟨old.1,new.2⟩
  let w := outside.fill sw.newFirst sw.newSecond hw
  have rW (i : ℕ) (ne : i ≠ k+1) : w.shape i = x.shape i := update_of_ne ne _ _
  refine ⟨w,⟨rfl,fun i ne => (rW i ne).symm⟩,h.marks,?_⟩
  intro i ext
  by_cases e : i = k+1
  · subst i; exact update_self _ _ _
  · exact (rW i e).trans (h.shape i ext e)

end BandKernel
end Fourier.RectangleSchedule.UnitGrid
