import Fourier.FmmLaneAngles

/-!
# Exact failure, ideal sparse-tree angles and their rounded counterparts

The one-lane semantics includes every raw source label. The geometric
tree is selected by the live label if present, with no mass otherwise.
Each step has an exact rounded-ratio action on its paired target bits.
The ideal comparison agrees with the geometric tree on the prepared
guard sector and is uniformly close even off that sector.
-/

noncomputable section
namespace Fourier.Fmm.Lane
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect
open Exterior.Batch CliffordT.Boolean.Arithmetic.Cordic

variable {a : Plan} {n h g : ℕ} {Z I : Type*} [Fintype Z]

open Classical in
def parse (label : I ↪ Bits (a.d+1)) (j : ℕ) (v : Bits (a.d+1)) : Option (Fin a.J × I) :=
  if hj : j < a.J then
    if hv : ∃ i, label i = v then some (⟨j,hj⟩,Classical.choose hv) else none
  else none

theorem parse_hit {label : I ↪ Bits (a.d+1)} (j : Fin a.J) (i : I) :
    parse (a := a) label j.val (label i) = some (j,i) := by
  have e : ∃ r, label r = label i := ⟨i,rfl⟩
  rw [parse,dif_pos j.isLt,dif_pos e,label.injective (Classical.choose_spec e)]

theorem parse_miss {label : I ↪ Bits (a.d+1)} (j : ℕ) {v : Bits (a.d+1)}
    (miss : ∀ i, v ≠ label i) : parse (a := a) label j v = none := by
  have e : ¬∃ i, label i = v := fun ⟨i,h⟩ => miss i h.symm
  simp [parse,e]

def query (a : Plan) (r : Route n a.d g) (target : Z ↪ Bits (a.d+1))
    (source : I ↪ Bits (a.d+1)) : Query a n (a.d+1) Z I where
  wire := r.partner
  label := target
  key x := parse (a := a) source (r.command x).slot (r.command x).query
  stable x i v := by
    have e {m : ℕ} (w : Word m n) (hw : ∀ j, w j ≠ r.partner i) :
        Function.update x (r.partner i) v ∘ w = x ∘ w :=
      funext fun j => Function.update_of_ne (hw j) _ _
    simp only [Route.command,e r.addr (fun j => r.noAddr j i),e r.source (fun j => r.noSource j i)]

def angle (a : Plan) (r : Route n a.d g) (D : Dictionary h a.d) (side : Bool)
    (j : Fin (a.d+1)) (x : Bits n) := Ratio.angle ((r.command x).payload D a.R side j)

def failure (a : Plan) (r : Route n a.d g) (D S : Dictionary h a.d) (side : Bool)
    (x : Bits n) := Guard.failed D S a.R side (r.command x)

structure Certified (a : Plan) (r : Route n a.d g) (D S : Dictionary h a.d) (side : Bool)
    (T : Tree n (a.d+1) Z) : Prop where
  wire : T.wire = r.partner
  marker : ∀ x, failure a r D S side x = true ↔ T.mass (a.d+1) x = 0
  close : ∀ x, x r.enabled = !(failure a r D S side x) → ∀ j,
    Fmm.Gate.Close a (angle a r D side j x) (T.theta j x)

theorem marker_iff {v w : ℕ} (hw : 0 < w) {t : ℝ} (nonneg : 0 ≤ t) (e : 0 < v ↔ 0 < t) :
    Mark.failed v w = true ↔ t = 0 := by
  simp only [Mark.failed,decide_eq_true hw,Bool.and_true,Bool.not_eq_true',decide_eq_false_iff_not,e]
  exact ⟨fun h => le_antisymm (not_lt.mp h) nonneg, fun h => by simp [h]⟩

variable {r : Route n a.d g} {D S : Dictionary h a.d} {side : Bool}
  {T : Tree n (a.d+1) Z} (tab : Tree.Table a T)
  {pos : Z ↪ Fin (2^h)} {ip : I ↪ Fin (2^h)} {source : I ↪ Bits (a.d+1)}
  {mass : Z → ℕ} {cost : I → ℕ}

theorem certify (dict : D.Models T.label mass pos) (src : S.Models source cost ip)
    (wire : T.wire = r.partner) (live : ∀ i, 0 < cost i ∧ cost i < 2^a.R)
    (off : ∀ x, (∀ i, (r.command x).query ≠ source i) → T.mass (a.d+1) x = 0)
    (hit : ∀ x i, (r.command x).query = source i →
      ∃ tag : Z → Tag a.d,
        (∀ z t, key side t (T.label z) = key (!side) t (r.command x).query ↔ tag z = t) ∧
        (∀ z, tab.value x z =
          if Tag.number (tag z) = (r.command x).slot then mass z else 0)) :
    Certified a r D S side T := by
  have mark (x : Bits n) : failure a r D S side x = true ↔ T.mass (a.d+1) x = 0 := by
    by_cases e : ∃ i, (r.command x).query = source i
    · obtain ⟨i,e⟩ := e
      obtain ⟨tag,keys,terms⟩ := hit x i e
      have w : 0 < S.find a.R (r.command x).query := by
        rw [e,src.present i (live i).2]; exact (live i).1
      rw [failure,Guard.failed,root dict keys terms]
      exact marker_iff w (T.mass_nonneg _ _) (tab.root_positive x (Fin.last a.d) rfl)
    · push Not at e
      simp [failure,Guard.failed,Mark.failed,src.absent _ e,off x e]
  refine ⟨wire,mark,?_⟩
  intro x correct j
  by_cases e : failure a r D S side x = true
  · rw [e,Bool.not_true] at correct
    rw [angle,Command.angle,show (r.command x).enabled = false from correct,
      T.theta_empty _ _ ((mark x).mp e)]
    simp [Fmm.Gate.Close,desired,sq_nonneg]
  have enabled : x r.enabled = true := by simp [correct,e]
  have used : ∃ i, (r.command x).query = source i := by
    by_contra! dead
    exact e ((mark x).mpr (off x dead))
  obtain ⟨i,he⟩ := used
  obtain ⟨tag,keys,terms⟩ := hit x i he
  rw [angle,digit dict keys terms wire,enabled]
  exact tab.close j x

end Fourier.Fmm.Lane
