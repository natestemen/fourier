import Fourier.StaircaseParticleCatalog
import Fourier.FmmLaneSite

/-!
# The two sampling trees from one installed Cauchy dictionary

On every raw query the guard detects precisely the empty tree. On its
correctly enabled sector each digit angle is close to the geometric
conditional angle. This includes unused descriptor slots, the star
column and labels absent from the dictionary.
-/

noncomputable section
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Fmm Fmm.Rect
variable {a : Plan} {n h g : ℕ} {X Y : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)
    (r : Route n a.d g) {R C : Dictionary h a.d}

def rows := Lane.query a r S.rowLabel S.colLabel
def cols := Lane.query a r S.colLabel S.rowLabel

/-- Both arrays share a slot count. Their occupied positions may differ. -/
structure Loaded (S : Strict a X Y) (R C : Dictionary h a.d) : Prop where
  row : ∃ pos, R.Models S.rowLabel S.rowWord pos
  col : ∃ pos, C.Models S.colLabel S.colWord pos

theorem row_fits (i : X) : S.rowWord i < 2^a.R :=
  (mass_cap (S.rowWord_spec i) (S.row_range i).2).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold Plan.R; omega))

theorem col_fits (j : Option Y) : S.colWord j < 2^a.R :=
  (mass_cap (S.colWord_spec j) (S.col_range j).2).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold Plan.R; omega))

private theorem parse_term {I : Type} (source : I ↪ Bits (a.d+1))
    (x : Bits n) (i : I) (e : (r.command x).query = source i)
    (t : I → Tag a.d) (m : ℕ) :
    (match Lane.parse (a := a) source (r.command x).slot (r.command x).query with
      | none => 0
      | some (l,u) => if Tag.wire a (t u) = l then m else 0) =
    if Tag.number (t i) = (r.command x).slot then m else 0 := by
  rw [e]
  by_cases hj : (r.command x).slot < a.J
  · have p := Lane.parse_hit (a := a) (label := source) ⟨_,hj⟩ i
    rw [p]
    simp [Tag.wire,Fin.ext_iff]
  · have ne : Tag.number (t i) ≠ (r.command x).slot :=
      fun h => hj (h ▸ (Tag.wire a (t i)).isLt)
    simp [Lane.parse,hj,ne]

variable {S} (tab : Loaded S R C)

include tab in
theorem row_certified : Lane.Certified a r R C true (S.rowTree (rows S r)) := by
  obtain ⟨_,p⟩ := tab.row
  obtain ⟨_,q⟩ := tab.col
  refine Lane.certify (S.rowTable _) p q rfl (fun j => ⟨S.col_positive j,col_fits S j⟩) ?_ ?_
  · intro x off
    rw [Tree.root]
    simp [Strict.rowTree,rows,Lane.query,Lane.parse_miss (a := a) _ off,Packet.mass]
  · intro x j e
    refine ⟨fun i => S.geom.common i j,fun i t => ?_,fun i => ?_⟩
    · rw [e]; exact S.row_match i j t
    · have u := parse_term (a := a) r S.colLabel x j e (S.geom.common i) (S.rowWord i)
      rw [← u]
      simp only [Strict.rowTable,rows,Lane.query]
      cases Lane.parse (a := a) S.colLabel (r.command x).slot (r.command x).query with
      | none => rfl
      | some y => cases y; rfl

include tab in
theorem col_certified : Lane.Certified a r C R false (S.colTree (cols S r)) := by
  obtain ⟨_,p⟩ := tab.row
  obtain ⟨_,q⟩ := tab.col
  refine Lane.certify (S.colTable _) q p rfl (fun i => ⟨S.row_positive i,row_fits S i⟩) ?_ ?_
  · intro x off
    rw [Tree.root]
    simp [Strict.colTree,cols,Lane.query,Lane.parse_miss (a := a) _ off,Packet.mass]
  · intro x i e
    refine ⟨fun j => S.geom.common i j,fun j t => ?_,fun j => ?_⟩
    · rw [e]; exact S.col_match i j t
    · exact parse_term (a := a) r S.rowLabel x i e (fun u => S.geom.common u j) (S.colWord j)

end Fourier.Staircase.Cauchy
