import Fourier.StaircaseActiveQuery

/-!
# Writing public vertex fields from oriented axes

The two axes are cut back to the original physical bit width. The
orientation swap is its own inverse, including on the empty shape.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget RectangleSchedule.UnitGrid.Chunks

variable {α : Type} {m n k : ℕ} {X : Input α} {D : α → YoungDiagram}

namespace Axes
variable (H : Room X m)

def recover (σ : α → Strip.Orientation)
    (sel : ∃ j, ∀ a, X.data a j = Port.vertical (σ a))
    (A : Axes X m (fun a => orient (σ a) (D a))) : Axes X m D :=
  let h := X.flags (fun a _ => Port.vertical (σ a)) H.short (fun _ => sel)
  let z := X.zeros H.short
  let fit : ∀ a, (D a).card ≤ m := fun a => (orient_card (σ a) (D a)).symm.trans_le (A.fit a)
  ⟨fit,
    h.scalar A.rows A.cols z z (.choose .zero .left .third .right) (by decide) _
      (fun a i => by cases e : σ a <;> simp [e,Formula.value,Port.vertical,orient])
      (fun a _ => H.below ((row_bound _ _).trans (fit a))),
    h.scalar A.rows A.cols z z (.choose .zero .left .right .third) (by decide) _
      (fun a i => by cases e : σ a <;> simp [e,Formula.value,Port.vertical,orient])
      (fun a _ => H.below ((col_bound _ _).trans (fit a)))⟩

def write (A : Axes X m D) (H : Room X m) : X.Emits (fun a => shape m (D a)) :=
  (A.rows.work.append A.cols.work).rewire X.lib
    (by have := Nat.mul_pos H.pos X.big;omega) _ (by
      intro i
      obtain ⟨⟨j,b⟩,rfl⟩ := finProdFinEquiv.surjective i
      cases b using Fin.addCases with
      | left b =>
        refine .inl ⟨(finProdFinEquiv (j,b.castLE H.digits)).castAdd _,fun a => ?_⟩
        simp only [Fin.append_left,pack,Binary.field_at]
        exact (shape_at false (D a) j b).trans (same_bit (i := b) (j := b.castLE H.digits) rfl _)
      | right b =>
        refine .inl ⟨Fin.natAdd _ (finProdFinEquiv (j,b.castLE H.digits)),fun a => ?_⟩
        simp only [Fin.append_right,pack,Binary.field_at]
        exact (shape_at true (D a) j b).trans (same_bit (i := b) (j := b.castLE H.digits) rfl _))

def field (A : Axes X m D) (H : Room X m) {f : α → Bool}
    (hit : X.Emits (fun a (_ : Fin 1) => f a)) :
    X.Emits (fun a => Active.field m (f a) (D a)) :=
  (hit.append (A.write H)).select (Fin.cons (α := fun _ => Fin (1+vertexSize m))
    ((0 : Fin 1).castAdd _) (Fin.natAdd 1)) |>.map _ (by
      intro a
      funext i
      cases i using Fin.cases <;>
        simp only [Active.field,Function.comp_apply,Fin.cons_zero,Fin.cons_succ,Fin.append_left,
          Fin.append_right])

end Axes
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
