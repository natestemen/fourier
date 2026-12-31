import Fourier.StaircaseCauchyReady

/-!
# Output labels for the two launches

On the common rectangle both launches write identical bits. Rejection
is separated by a physical flag. Empty rows and empty columns have
separate private labels, even if both coordinate fields are zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost

namespace Wires
variable {a : Plan} {n h : ℕ} {X Y : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (w : Wires a n) (S : Strict a X Y)
    {R C : Dictionary (h+1) a.d}

def signal (l : Fin a.J) : Signal X (Option Y) → Payload a
  | .inl (i,j) => ⟨address a l,S.rowLabel i,S.colLabel j,true,false,false⟩
  | .inr (.inl (i,j)) => ⟨address a l,S.rowLabel i,S.colLabel j,true,false,true⟩
  | .inr (.inr (.inl i)) => seed a false (S.rowLabel i) (address a l) false
  | .inr (.inr (.inr j)) => seed a true (S.colLabel j) (address a l) false

def out : Seeds a (Signal X (Option Y)) n := fun p => w.pack (signal S p.1 p.2)

theorem out_inj : Function.Injective (w.out S) := by
  rintro ⟨l,x⟩ ⟨s,y⟩ e
  have h := w.injective_pack e
  change signal S l x = signal S s y at h
  rcases x with ⟨i,j⟩|⟨i,j⟩|i|j <;> rcases y with ⟨u,v⟩|⟨u,v⟩|u|v <;>
    simp [signal,seed,(address_inj a).eq_iff,S.rowLabel.injective.eq_iff,
      S.colLabel.injective.eq_iff] at h ⊢ <;> exact h

theorem right_wires : RightWires a (w.route true) (w.selection true)
    (w.ready true S.colLabel R C) where
  addr := rfl
  row := rfl
  col := rfl
  active := rfl
  blank _ := w.rd_target _

theorem left_wires : LeftWires a (w.route false) (w.selection false)
    (w.ready false S.rowLabel C R) where
  active := fun _ => w.injective.ne (by simp)
  off _ := w.rd_zero _

variable {S} (tab : Loaded S R C)

include w tab in
theorem right_hit (p : Fin a.J × Option Y) :
    hit a true S.colLabel R C p = true ↔ Packet.mass (S.geom.row p.1 p.2) ≠ 0 := by
  have o := w.origin true S.colLabel R C
  have t := o.live (row_certified _ tab) p
  rw [row_agree o _ _ (erase_id _ (o.blank _))] at t
  simp only [ready,route,rd_en,seed] at t
  exact t

include w tab in
theorem left_hit (p : Fin a.J × X) :
    hit a false S.rowLabel C R p = true ↔ Packet.mass (S.geom.col p.1 p.2) ≠ 0 := by
  have o := w.origin false S.rowLabel C R
  have t := o.live (col_certified _ tab) p
  rw [col_agree o _ _ (erase_id _ (o.blank _))] at t
  simp only [ready,route,rd_en,seed] at t
  exact t

include w tab in
theorem right_output : RightOutput S (w.route true) (w.selection true)
    (w.ready true S.colLabel R C) (w.out S) := by
  have he (i : X) (j : Option Y) :
      hit a true S.colLabel R C (S.geom.location i j,j) = true := by
    apply (w.right_hit tab _).mpr
    simp only [Geometry.location,Geometry.row_wire]
    exact (S.geom.row_pos (S.geom.common_match i j)).ne'
  have good (i : X) (j : Option Y) :
      w.out S (S.geom.location i j,.inl (i,j)) =
        partner (w.route true) (w.ready true S.colLabel R C (S.geom.location i j,j))
          (S.rowLabel i) := by
    rw [ready,he,partner,show (w.route true).partner = w.row from rfl,put_row]
    rfl
  refine ⟨good,?_,?_⟩
  · intro i j
    dsimp only
    rw [← good,show (w.selection true).target = w.target from rfl,out,out,toggle_target]
    rfl
  · intro l j e
    have off := Bool.eq_false_iff.mpr (fun h => (w.right_hit tab (l,j)).mp h e)
    rw [ready,off]
    rfl

include w tab in
theorem left_output : LeftOutput S (w.route false) (w.ready false S.rowLabel C R)
    (w.out S) := by
  constructor
  · intro i j
    have he : hit a false S.rowLabel C R (S.geom.location i j,i) = true := by
      apply (w.left_hit tab _).mpr
      simp only [Geometry.location,Geometry.col_wire]
      exact (S.geom.col_pos (S.geom.common_match i j)).ne'
    dsimp only
    rw [ready,he,partner,show (w.route false).partner = w.col from rfl,put_col]
    rfl
  · intro l i e
    have off := Bool.eq_false_iff.mpr (fun h => (w.left_hit tab (l,i)).mp h e)
    rw [ready,off]
    rfl

end Wires
end Fourier.Staircase.Cauchy
