import Fourier.StaircaseActiveWrite

/-!
# Recovering the compressed column multiplicities on a short tape

A threshold count is used only on the public short axis. Deletion
of repeated heights is independent of multiplicities. The canonical
list is obtained at the first sort, before either mask is formed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget RectangleSchedule.UnitGrid.Chunks Cauchy.Cuts.Runs
open Cauchy.Cuts.Runs.Move

variable {α : Type} {m n k : ℕ} {X : Input α} {D : α → YoungDiagram}
    {v : α → Fin n → ℕ} {A : α → Fin n → Run}

namespace Input.Has

def pred (V : X.Has v) : X.Has (fun a i => v a i - 1) :=
  let z := X.zeros V.short
  V.scalar z z z z (.minus .left .one) (by decide) _ (fun _ _ => rfl)
    (fun a i => (Nat.sub_le _ _).trans_lt (V.fit a i))

def consOne (V : X.Has v) (pos : 0 < n) (more : n+1 ≤ X.cap) :
    X.Has (fun a => Fin.cons (α := fun _ => ℕ) 1 (v a)) :=
  ⟨V.work.rewire X.lib (Nat.mul_pos pos X.big) _ (by
    intro j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    cases i using Fin.cases with
    | zero =>
      exact .inr ⟨Digit.binary X.width 1 t,fun _ => by simp only [pack,Binary.field_at,Fin.cons_zero]⟩
    | succ i =>
      exact .inl ⟨finProdFinEquiv (i,t),fun _ => by simp only [pack,Binary.field_at,Fin.cons_succ]⟩),
    fun a i => by
      cases i using Fin.cases with
      | zero =>
        rw [Fin.cons_zero]
        exact Nat.lt_two_pow_self.trans_le (Nat.pow_le_pow_right (by decide) X.big)
      | succ i => rw [Fin.cons_succ];exact V.fit a i,more⟩

end Input.Has

namespace Axes
variable (H : Room X m) (D₀ : Axes X m D)

def candidate : X.Has (fun a => candidates m (D a)) :=
  ⟨D₀.cols.work.rewire X.lib (Nat.mul_pos H.pos X.big) _ (by
    intro j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    cases i using Fin.addCases with
    | left i =>
      exact .inr ⟨Digit.binary X.width (i.val+1) t,fun _ => by
        simp only [pack,Binary.field_at,candidates,Fin.append_left]⟩
    | right i =>
      exact .inl ⟨finProdFinEquiv (i,t),fun _ => by
        simp only [pack,Binary.field_at,candidates,Fin.append_right]⟩),
    fun a i => by
      cases i using Fin.addCases with
      | left i => rw [candidates,Fin.append_left];exact H.below (i.isLt.trans_le H.upper)
      | right i => rw [candidates,Fin.append_right];exact D₀.cols.fit a i,H.room⟩

def drops : X.Has (fun a => retain (candidates m (D a)) (Survives (D a))) :=
  let C := D₀.candidate H
  let z := X.zeros C.short
  C.scalar (D₀.query H C.pred) (D₀.query H C) z z
    (.choose .third .right .left .zero) (by decide) _
    (by
      intro a i
      simp only [Formula.value,retain,Survives,drop,Nat.sub_pos_iff_lt]
      split_ifs <;> omega)
    (by
      intro a i
      rw [retain]
      split
      · exact C.fit a i
      · exact Nat.two_pow_pos _)

def heights (D₀ : Axes X m D) (H : Room X m) (normal : ∀ a, Normal (D a) (A a))
    (room : n ≤ X.cap) :
    X.Has (fun a i => (A a i).height) :=
  (D₀.drops H).compact _ room (fun a => compact_drops (D₀.fit a) (normal a))

def widths (D₀ : Axes X m D) (H : Room X m) (normal : ∀ a, Normal (D a) (A a))
    (room : n ≤ X.cap) :
    X.Has (fun a i => (A a i).width) :=
  let V := D₀.heights H normal room
  let z := X.zeros V.short
  (D₀.query H V.pred).scalar (D₀.query H V) z z z (.minus .left .right) (by decide) _
    (fun a i => ((normal a).widths i).symm)
    (fun a i => H.below (by
      rw [(normal a).widths,drop]
      exact (Nat.sub_le _ _).trans ((row_bound _ _).trans (D₀.fit a))))

def slots (D₀ : Axes X m D) (H : Room X m) (normal : ∀ a, Normal (D a) (A a))
    (pos : 0 < n) (more : n+1 ≤ X.cap) :
    X.Has (fun a => modeSlots (A a)) :=
  let V := D₀.heights H normal ((Nat.le_succ _).trans more)
  let z := X.zeros V.short
  let next := V.scalar z z z z (.plus .left .one) (by decide) _
    (fun a i => show _ = (A a i).height+1 from rfl) (by
      intro a i
      have b := D₀.fit a
      have space := H.space
      change (A a i).height+1 < _
      by_cases p : 0 < (A a i).height
      · have e := Finset.mem_range.mp (Finset.mem_filter.mp
          ((supported (D a) _).mp ((normal a).sound i p)).2).1
        omega
      · omega)
  next.consOne pos more

end Axes
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
