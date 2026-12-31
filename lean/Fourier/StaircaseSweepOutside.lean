import Fourier.StaircaseSweepBandCircuit

/-!
# Distinct exterior controls of a band pair

Two final cuts which differ only inside the rectangle specify the
same exterior. Taking one representative per exterior yields disjoint
sets of ordinary inputs and outputs. The input cover follows by
injectivity of the ordinary transform and the output cover.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Slice Strip

namespace Surround
variable {n r q : ℕ} {s : Orientation} (P : Place n r q)

def Exterior := {j : ℕ // j ≤ P.pre.length ∨ P.pre.length+(r+q) ≤ j}
def erase (Y : P.Exit s) : BitTable P.tail × (Exterior P → YoungDiagram) :=
  (Y.bits,fun i => Y.shape i.val)
abbrev Control (s : Orientation) := Set.range (erase (s := s) P)
instance finite (s : Orientation) : Fintype (Control P s) := Fintype.ofFinite _

def choose (t : Control P s) := t.property.choose
theorem chosen (t : Control P s) : erase P (choose P t) = t.val := t.property.choose_spec

variable {a : Frontier} {cs : List Cell} (ok : P.Valid)
    (av : Ready r q a cs)

def insert (z : Σ t : Control P s, (P.active (choose P t)).Cut a cs) :=
  P.put (choose P z.1) ok av z.2

include ok av in
theorem injective : Function.Injective (insert (s := s) P ok av) := by
  rintro ⟨t,x⟩ ⟨u,y⟩ eq
  have h : t = u := by
    apply Subtype.ext
    rw [← chosen P t,← chosen P u]
    apply Prod.ext
    · funext j
      have e := congrArg (fun L => L.bits ⟨j.val,List.mem_append_right _ j.property⟩) eq
      change P.sew _ _ _ = P.sew _ _ _ at e
      rw [P.sew_tail _ x.bits (P.distinct ok av).2 j.property,
          P.sew_tail _ y.bits (P.distinct ok av).2 j.property] at e
      exact e
    · funext j
      have e := congrArg (fun L => L.shape j.val) eq
      change P.stitch _ x _ = P.stitch _ y _ at e
      rw [P.outer _ x av.shuffle.2.2 j.property,P.outer _ y av.shuffle.2.2 j.property] at e
      exact e
  subst u
  exact congrArg (Sigma.mk t) (P.put_injective _ ok av eq)

private theorem swap (Y U : P.Exit s) (e : erase P Y = erase P U) :
    ∀ x : (P.active U).OpenOutput r q, ∃ y : (P.active Y).OpenOutput r q,
      P.put Y ok (Place.end_ready r q) y = P.put U ok (Place.end_ready r q) x := by
  obtain ⟨bits,sh⟩ := Prod.mk.inj e
  have same (j : ℕ) (h : j ≤ P.pre.length ∨ P.pre.length+(r+q) ≤ j) :
      Y.shape j = U.shape j := congrFun sh ⟨j,h⟩
  have geom : P.active Y = P.active U := by
    rw [Place.active,Place.active,same _ (Or.inl le_rfl),same _ (Or.inr le_rfl),bits]
  intro x
  have cast : ∀ g : Geometry, g = P.active U →
      ∃ y : g.OpenOutput r q, y.shape = x.shape := by
    rintro g rfl
    exact ⟨x,rfl⟩
  obtain ⟨y,hy⟩ := cast _ geom
  refine ⟨y,Cut.ext ?_ ?_⟩
  · exact (P.sew_nil Y.bits y.bits).trans (bits.trans (P.sew_nil U.bits x.bits).symm)
  · funext j
    change P.stitch Y y j = P.stitch U x j
    rw [Place.stitch,Place.stitch,hy]
    split
    · rfl
    · exact same _ (by omega)

theorem covers : Function.Surjective (insert (s := s) P ok (Place.end_ready r q)) := by
  intro Y
  let t : Control P s := ⟨erase P Y,Y,rfl⟩
  obtain ⟨y,e⟩ := swap P ok (choose P t) Y (chosen P t) (P.innerEnd Y)
  exact ⟨⟨t,y⟩,e.trans (P.fill_end _ ok)⟩

end Surround
end Fourier.Staircase.Sweep
