import Fourier.FrontierMargins

/-!
# Peeling a physical crossing off a frontier

Separate an arbitrary cut into the exterior records and one geometric
valley or peak. Both inverse maps put the middle shape back. The lower
inverse additionally restores the current table bit from the size
deficit of the valley. These are inverse constructions at the level of
individual labels, before taking any linear combinations.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry

open Edge DiagramWindow Function
variable {a b : Frontier} {c : Cell} {cs : List Cell} {k : ℕ} {g : Geometry}

abbrev Lower (g : Geometry) (a : Frontier) (c : Cell) (cs : List Cell) (k : ℕ) :=
  Σ z : g.Spectator a c cs k,
    SignedValley (g.sign (col c.2)) (z.shape k) (z.shape (k+2)) (g.rowSize c z.bits)

abbrev Upper (g : Geometry) (a : Frontier) (c : Cell) (cs : List Cell) (k : ℕ) :=
  Σ z : g.Spectator a c cs k,
    SignedPeak (g.sign (col c.2)) (z.shape k) (z.shape (k+2)) (g.rowSize c z.bits)

private theorem lower_ext {x y : g.Lower a c cs k} (hz : x.1 = y.1)
    (hk : x.2.val = y.2.val) : x = y := by
  rcases x with ⟨s,x⟩
  rcases y with ⟨t,y⟩
  dsimp only at hz hk
  subst t
  exact congrArg (Sigma.mk s) (Subtype.ext hk)

private theorem upper_ext {x y : g.Upper a c cs k} (hz : x.1 = y.1)
    (ht : x.2.val = y.2.val) : x = y := by
  rcases x with ⟨s,x⟩
  rcases y with ⟨t,y⟩
  dsimp only at hz ht
  subst t
  exact congrArg (Sigma.mk s) (Subtype.ext ht)

variable (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)

include step opp fresh in
private theorem lower_facts (x : g.Cut a (c :: cs)) :
    g.Margin c (expose fresh x.bits).2 (x.shape k) (x.shape (k+2)) ∧
    Young.StripSeed.Valid (dualSign (g.sign (col c.2))) (x.shape (k+1)) (x.shape k) ∧
    Young.StripSeed.Valid (g.sign (col c.2)) (x.shape (k+1)) (x.shape (k+2)) ∧
    (x.shape k).card + (if (expose fresh x.bits).1 then 1 else 0) =
      (x.shape (k+1)).card + g.rowSize c (expose fresh x.bits).2 :=
  (input_iff opp fresh x.bits _ _ _).mp ⟨x.link k _ step.first, x.link (k+1) _ step.second⟩

def readLower (x : g.Cut a (c :: cs)) : g.Lower a c cs k := by
  have fact := lower_facts step opp fresh x
  let z : g.Spectator a c cs k := {
    bits := (expose fresh x.bits).2
    shape := update x.shape (k+1) g.left
    blank := update_self _ _ _
    outside := ((outside_bits step fresh x.bits).mp (x.outside k)).update step.inside _
    margin := by simpa using fact.1 }
  refine ⟨z, ⟨x.shape (k+1), ?_, ?_, ?_⟩⟩
  · simpa [z] using fact.2.1
  · simpa [z] using fact.2.2.1
  · have eq := fact.2.2.2
    simp [z]
    split_ifs at eq <;> omega

def writeLower (x : g.Lower a c cs k) : g.Cut a (c :: cs) := by
  let z := x.1
  let K := x.2
  let u := bit (z.shape k) K.val (g.rowSize c z.bits)
  let T := (expose fresh).symm (u,z.bits)
  let f := update z.shape (k+1) K.val
  have he : expose fresh T = (u,z.bits) := Equiv.apply_symm_apply _ _
  have outer : g.Outside a k T f := by
    rw [outside_bits step fresh T, he]
    exact z.outside.update step.inside K.val
  refine outer.fill step.first step.second ((input_iff opp fresh T _ _ _).mpr ?_)
  simp only [he, f, update_self, update_of_ne (Nat.ne_of_lt (Nat.lt_succ_self k)),
    update_of_ne (Nat.ne_of_gt (Nat.lt_succ_self (k+1)))]
  exact ⟨z.margin,K.property.1,K.property.2.1,valley_deficit K⟩


private theorem refill {f : ℕ → YoungDiagram} {X : YoungDiagram} (h : f (k+1) = X) :
    update f (k+1) X = f := h ▸ update_eq_self _ _

def lowerEquiv : g.Lower a c cs k ≃ g.Cut a (c :: cs) where
  toFun := writeLower step opp fresh
  invFun := readLower step opp fresh
  left_inv x := by
    apply lower_ext
    · apply Spectator.ext
      · simp [readLower, writeLower, Outside.fill]
      · simp only [readLower, writeLower, Outside.fill, update_idem, refill x.1.blank]
    · exact update_self _ _ _
  right_inv x := by
    apply Cut.ext
    · apply (expose fresh).injective
      simp only [writeLower, readLower, Outside.fill, Equiv.apply_symm_apply,
        update_of_ne (Nat.ne_of_lt (Nat.lt_succ_self k))]
      exact Prod.ext (deficit (lower_facts step opp fresh x).2.2.2) rfl
    · simp only [writeLower, readLower, Outside.fill, update_idem, update_eq_self]

def readUpper (x : g.Cut b cs) : g.Upper a c cs k := by
  have fact := (output_iff opp x.bits _ _ _).mp
    ⟨x.link k _ step.newFirst,x.link (k+1) _ step.newSecond⟩
  let z : g.Spectator a c cs k := {
    bits := x.bits
    shape := update x.shape (k+1) g.left
    blank := update_self _ _ _
    outside := ((outside_frontier step).mpr (x.outside k)).update step.inside _
    margin := by simpa using fact.1 }
  refine ⟨z, ⟨x.shape (k+1), ?_, ?_, ?_⟩⟩
  · simpa [z] using fact.2.1
  · simpa [z] using fact.2.2.1
  · simpa [z] using fact.2.2.2

def writeUpper (x : g.Upper a c cs k) : g.Cut b cs := by
  let z := x.1
  let T := x.2
  have outer := (outside_frontier step).mp (z.outside.update step.inside T.val)
  refine outer.fill step.newFirst step.newSecond ((output_iff opp z.bits _ _ _).mpr ?_)
  simp only [update_self, update_of_ne (Nat.ne_of_lt (Nat.lt_succ_self k)),
    update_of_ne (Nat.ne_of_gt (Nat.lt_succ_self (k+1)))]
  exact ⟨z.margin,T.property⟩

def upperEquiv : g.Upper a c cs k ≃ g.Cut b cs where
  toFun := writeUpper step opp
  invFun := readUpper step opp
  left_inv x := by
    apply upper_ext
    · apply Spectator.ext
      · rfl
      · simp only [readUpper, writeUpper, Outside.fill, update_idem, refill x.1.blank]
    · exact update_self _ _ _
  right_inv x := by
    apply Cut.ext
    · rfl
    · simp only [writeUpper, readUpper, Outside.fill, update_idem, update_eq_self]


/-- A family of physical signed tiles with the exterior vertices and
unspent bits held fixed. Compatibility is checked on the two neighbors,
and the orientation is the actual sign of the upward edge. -/
def sectors (g : Geometry) (a : Frontier) (c : Cell) (cs : List Cell) (k : ℕ) :
    Split (g.Lower a c cs k) (g.Upper a c cs k) :=
  signedSplit (ι := g.Spectator a c cs k) (fun _ => g.sign (col c.2))
    (fun z => z.shape k) (fun z => z.shape (k+2)) (fun z => g.rowSize c z.bits)

def swap : Split (g.Cut a (c :: cs)) (g.Cut b cs) where
  Sector := (g.sectors a c cs k).Sector
  tile := (g.sectors a c cs k).tile
  incoming := (g.sectors a c cs k).incoming.trans (lowerEquiv step opp fresh)
  outgoing := (g.sectors a c cs k).outgoing.trans (upperEquiv step opp)

variable {r q : ℕ} (signs : g.Opposite r q)

/-- A real split at every legal location of the public schedule. -/
def splits (signs : g.Opposite r q) : Splits r q g.basis :=
  fun ready adjacent => swap (ready.swapAt adjacent)
    (signs _ ready.fresh.1 _ ready.fresh.2.1) ready.fresh.2.2

/-- The whole geometric transform, with all auxiliary hits exhausted. -/
def rectangle (signs : g.Opposite r q) :
    (g.Cut (initial r q) (cells r q) → ℂ) ≃ₗ[ℂ] (g.Cut (finalPath r q) [] → ℂ) :=
  rectangleEquiv (splits signs)

theorem rectangle_inverse (signs : g.Opposite r q)
    (x : g.Cut (initial r q) (cells r q) → ℂ) :
    (rectangle signs).symm (rectangle signs x) = x :=
  LinearEquiv.symm_apply_apply _ _

theorem rectangle_surjective (signs : g.Opposite r q)
    (y : g.Cut (finalPath r q) [] → ℂ) :
    rectangle signs ((rectangle signs).symm y) = y :=
  LinearEquiv.apply_symm_apply _ _

end Fourier.RectangleSchedule.Geometry
