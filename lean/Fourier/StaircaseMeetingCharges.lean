import Fourier.StaircaseMeetingRows
import Fourier.StaircaseMeetingDeltas

/-!
# Both signs and the area increment of an incident edge

The axes give the height support by compaction, followed by two
row queries. A dot product of drop heights with multiplicities gives
the area for each of the two diagrams.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Rebuild
open CliffordT RectangleSchedule.UnitGrid.Chunks
open Exchange.OpenRun Exchange.OpenRun.Padding.Active
open DiagramWindow YoungDiagram Young.StripSeed Strip
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move

variable {α : Type} {m k n c d : ℕ} {X : Input α} {R S : α → YoungDiagram}
    {x y : α → Fin k → ℕ} {a : FiniteExterior.Plan}

def Small (X : Input α) (c : ℕ) (x : α → Fin k → ℕ) := ∃ A : X.Has x, A.price ≤ c

theorem Small.sub (U : Small X c x) (V : Small X d y) :
    Small X (c+d+4) (fun z i => x z i - y z i) := by
  obtain ⟨A,p⟩ := U
  obtain ⟨B,q⟩ := V
  let z := X.zeros A.short
  refine ⟨A.scalar B z z z (.minus .left .right) (by decide) _ (fun _ _ => rfl)
    (fun t i => (Nat.sub_le _ _).trans_lt (A.fit t i)),?_⟩
  change A.price + (B.price + (1+(1+1))) + 1 ≤ _
  omega

theorem Small.neg (U : Small X c x) :
    Small X (c+5) (fun z i => (2^X.width-(x z i%2^X.width))%2^X.width) := by
  obtain ⟨A,p⟩ := U
  let z := X.zeros A.short
  let max := X.fixed (fun _ => 2^X.width-1) A.short (fun _ => Nat.sub_lt (Nat.two_pow_pos X.width) (by decide))
  refine ⟨A.scalar max z z z
    (.choose .zero .left (.minus .right (.minus .left .one)) .zero)
    (by decide) _ ?_ (fun _ _ => Nat.mod_lt _ (Nat.two_pow_pos _)),?_⟩
  · intro t i
    have e := A.fit t i
    rw [Nat.mod_eq_of_lt e]
    simp only [Formula.value]
    split
    · rw [Nat.mod_eq_of_lt (by omega)];omega
    · rw [Nat.eq_zero_of_not_pos (by assumption : ¬0 < x t i),Nat.sub_zero,Nat.mod_self]
  change A.price + (1+(1+(1+1))) + 1 ≤ _
  omega

theorem Small.send (U : Small X c x) :
    CanWrite X.unit c X.data (fun z => pack X.width (x z)) := by
  obtain ⟨A,p⟩ := U
  exact CanWrite.ofTask A.work p

def axes (H : Room X m) (R : α → YoungDiagram) (cap : ∀ z, (R z).card ≤ m)
    (data : Reads X.data (fun z => shape m (R z))) (s : Orientation) :
    Axes X m (fun z => Peel.Diagram.turn s (R z)) := by
  cases s
  · exact ⟨fun z => (Peel.Diagram.card _ _).trans_le (cap z),
      (H.axes R cap data true).change _ (fun _ _ => by simp [leg,Peel.Diagram.turn]),
      (H.axes R cap data false).change _ (fun _ _ => by simp [leg,Peel.Diagram.turn])⟩
  · exact ⟨cap,H.axes R cap data false,H.axes R cap data true⟩

variable (H : Room X m)
    (B : YoungDiagram → ListAt a) (norm : ∀ D : YoungDiagram, D.card ≤ m → Normal D (B D))
    (room : Nat.sqrt (2*m) ≤ a.K) (short : a.K ≤ X.cap)
    (cap : ∀ z, (R z).card ≤ m) (data : Reads X.data (fun z => shape m (R z)))

include H B norm short cap data in
theorem areaWord : Small X 395 (fun z (_ : Fin 1) => (R z).card) := by
  let A : Axes X m R := ⟨cap,H.axes R cap data false,H.axes R cap data true⟩
  have normal (z : α) := norm (R z) (cap z)
  have ok := (Nat.sub_le a.K 1).trans short
  let h := A.heights H normal ok
  let w := A.widths H normal ok
  let out := (h.dot w).select (fun j : Fin (1*X.width) => (finProdFinEquiv.symm j : Fin 1 × Fin X.width).2)
  refine ⟨⟨out.map _ ?_,fun z _ => H.below (cap z),a.positive.trans short⟩,?_⟩
  · intro z
    funext j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    simp only [Function.comp_apply,Equiv.symm_apply_apply,Exchange.OpenRun.Padding.Active.pack,Binary.field_at,
      Exchange.OpenRun.Padding.Active.area ((normal z).describes (a := a) rfl)]
    rfl
  · change h.price + w.price + 1 ≤ _
    unfold h w
    rw [height_price,width_price]
    rw [show A.rows.price = 1 from rfl,show A.cols.price = 1 from rfl]

def lines (m : ℕ) (a : FiniteExterior.Plan) (R S : α → YoungDiagram) (s : Orientation)
    (z : α) := intervals a m s ((S z).cells \ (R z).cells)

theorem Small.change (A : Small X c x) (price : c ≤ d) (e : ∀ z i, x z i = y z i) :
    Small X d y := by
  obtain ⟨U,p⟩ := A
  exact ⟨U.change _ e,p.trans price⟩

theorem axes_price (s : Orientation) :
    (axes H R cap data s).rows.price = 1 ∧ (axes H R cap data s).cols.price = 1 := by
  cases s <;> exact ⟨rfl,rfl⟩

variable (fit : ∀ z, (S z).card ≤ m) (data' : Reads X.data (fun z => shape m (S z)))
    (s : Orientation) (v : ∀ z, Valid s (R z) (S z))

include H B norm short cap data fit data' v in
theorem amount :
    Small X 794 (fun z (_ : Fin 1) => ((S z).cells \ (R z).cells).card) := by
  apply ((areaWord H B norm short fit data').sub (areaWord H B norm short cap data)).change le_rfl
  intro z _
  exact (Finset.card_sdiff_of_subset (cells_subset_iff.mpr (v z).le)).symm

include H room short cap data fit data' v in
theorem fields :
    Small X 250 (fun z i => (lines m a R S s z i).lo) ∧
    Small X 250 (fun z i => (lines m a R S s z i).hi) ∧
    Small X 504 (fun z i => (lines m a R S s z i).width) := by
  let U := axes H R cap data s
  let V := axes H S fit data' s
  let t := fun z => Peel.Diagram.horizontal (v z)
  let I := indices H U V t room short
  obtain ⟨p,q⟩ : U.rows.price = 1 ∧ U.cols.price = 1 := axes_price H cap data s
  obtain ⟨r,u⟩ : V.rows.price = 1 ∧ V.cols.price = 1 := axes_price H fit data' s
  have price : I.price = 76 := by unfold I;rw [indices_price,p,q,r,u]
  let C := fun z => Profile.LocalRows.changed s ((S z).cells \ (R z).cells)
  have lo : Small X 250 (fun z (i : Fin a.K) =>
      Profile.LocalRows.first (C z) (Profile.LocalRows.index (C z) m i.val)) := by
    refine ⟨(U.query H I).change _ ?_,?_⟩
    · intro z i
      unfold C
      rw [Profile.LocalRows.changes,row,query_index (U.fit z)]
      exact (Profile.LocalRows.positions (t z) (V.fit z) _).1.symm
    · change (U.query H I).price ≤ _
      rw [query_price,p,q,price]
      decide
  have hi : Small X 250 (fun z (i : Fin a.K) =>
      Profile.LocalRows.last (C z) (Profile.LocalRows.index (C z) m i.val)) := by
    refine ⟨(V.query H I).change _ ?_,?_⟩
    · intro z i
      unfold C
      rw [Profile.LocalRows.changes,row,query_index (V.fit z)]
      exact (Profile.LocalRows.positions (t z) (V.fit z) _).2.symm
    · change (V.query H I).price ≤ _
      rw [query_price,r,u,price]
      decide
  cases s with
  | vertical =>
    exact ⟨lo,hi,⟨X.fixed (fun _ => 1) short (fun _ => by
      change 1 < 2^X.width;have := H.space;omega),by change 1 ≤ 504;decide⟩⟩
  | horizontal =>
    refine ⟨⟨I,price.le.trans (by decide)⟩,?_,?_⟩
    · let top := X.fixed (fun _ => m) short (fun _ => H.below le_rfl)
      let z := X.zeros short
      refine ⟨I.scalar top z z z (.choose .left .right (.plus .left .one) .left) (by decide)
        _ ?_ (fun _ _ => H.below (min_le_right _ _)),?_⟩
      · intro z i
        simp only [Formula.value,lines,intervals,rows,row,Peel.Diagram.turn]
        split <;> omega
      · change I.price + (1+(1+(1+1))) + 1 ≤ _
        omega
    · exact (hi.sub lo).change le_rfl (fun z i => by
        unfold C
        rw [Profile.LocalRows.changes]
        rfl)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Rebuild
