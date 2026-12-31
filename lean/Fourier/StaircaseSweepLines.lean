import Fourier.StaircaseSweepCompressed

/-!
# Several signed runs on each side of a meeting

A list of run boundaries may skip positions matched outside the
rectangle. The retained positions in every line still form a single
interval. Every adjacent transposition of that interval is induced by
a transposition inside the original line.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Contents Contents.Reading Young Young.StripSeed Strip Equiv

variable {n k m r a : ℕ} {s d : Orientation}

def lineCount (d : Orientation) (A : Shape k) : ℕ :=
  match d with
  | .horizontal => A.val.colLen 0
  | .vertical => A.val.rowLen 0

theorem line_positive (d : Orientation) (A : Shape k) (i : ℕ) :
    i < lineCount d A ↔ 0 < Reading.length d A.val i := by
  cases d
  · exact YoungDiagram.mem_iff_lt_rowLen.symm.trans YoungDiagram.mem_iff_lt_colLen
  · exact YoungDiagram.mem_iff_lt_colLen.symm.trans YoungDiagram.mem_iff_lt_rowLen

theorem line_end (d : Orientation) (A : Shape k) :
    offset d A.val (lineCount d A) = k := by
  unfold offset
  rw [Finset.filter_eq_self.mpr]
  · exact A.property
  intro x hx
  apply (line_positive d A _).mpr
  have lt : withinLine d x < Reading.length d A.val (Reading.line d x) := by
    apply (Reading.mem d).mp
    rwa [cell_eta]
  omega

theorem line_mono (d : Orientation) (A : Shape k) : Monotone (offset d A.val) :=
  monotone_nat_of_le_succ (by intro i;rw [offset_next];omega)

theorem select_in_line (P : Retained k m) (o l : ℕ) (fit : o+l ≤ k) (u : Fin P.count)
    (lo : P.p o ≤ (P.interval.slot u).val) (hi : (P.interval.slot u).val < P.p (o+l)) :
    ∃ z, (StripSeed.band o k l fit).slot z = P.select u := by
  obtain ⟨left,right⟩ := P.at_select u
  have a : o ≤ (P.select u).val := by
    by_contra! h
    have := P.mono (show (P.select u).val + 1 ≤ o from h) (by omega)
    omega
  have b : (P.select u).val < o+l := by
    by_contra! h
    have := P.mono h (P.select u).isLt.le
    omega
  exact ⟨⟨(P.select u).val-o,by omega⟩,Fin.ext (Nat.add_sub_of_le a)⟩

namespace Tile
variable {W : Tile n} {c : Bool} {ν : Shape a} {V : Tableau ν} {μ : Shape m}

abbrev Shapes (W : Tile n) := ∀ c, Shape (W.side c).size

def AllLines (W : Tile n) (A : W.Shapes) (s d : Orientation) (v : W.Source s) :=
  ∀ c i, ∀ g : GroupN (Reading.length (sign d c) (A c).val i),
    (W.side c).slots.anyCarrier (axis c) s W.reach ((Reading.run (sign d c) (A c) i).embed g) v =
      ((sign d c).character g : ℂ) • v

namespace Fiber

variable (F : W.Fiber c s V μ) {A : W.Shapes} {v : W.Source s}

theorem line_swap (h : W.AllLines A s d v) (t : ℕ) (u w : Fin F.rank.count) (ne : u ≠ w)
    (lo : F.rank.p (offset (sign d c) (A c).val t) ≤ (F.letter u).val)
    (hi : (F.letter w).val < F.rank.p (offset (sign d c) (A c).val (t+1)))
    (lt : (F.letter u).val < (F.letter w).val) :
    (W.side c).slots.anyCarrier (axis c) s W.finish (F.rank.transpose u w) (W.ordinary s v) =
      ((sign d c).phase : ℂ) • W.ordinary s v := by
  rw [offset_next] at hi
  have fit := Reading.fits (sign d c) (A c) t
  obtain ⟨i,ei⟩ := select_in_line F.rank _ _ fit u lo (lt.trans hi)
  obtain ⟨j,ej⟩ := select_in_line F.rank _ _ fit w (lo.trans lt.le) hi
  have e : (Reading.run (sign d c) (A c) t).embed (swap i j) = F.rank.transpose u w := by
    rw [Reading.run,Interval.embed_swap,ei,ej]
    rfl
  have nij : i ≠ j := fun h => ne (F.rank.injective
    (ei.symm.trans (by rw [h];exact ej)))
  have phase (e : Orientation) : e.character (swap i j) = e.phase := by
    cases e <;> simp [Orientation.character,Orientation.phase,Perm.sign_swap nij]
  have given := h c t (swap i j)
  rw [e,phase] at given
  apply ((W.side c).slots.any_natural_transfer (axis c) s W.reach W.route
    (List.Perm.refl _) _ v).trans
  exact (congrArg (W.ordinary s) given).trans (map_smul _ _ _)

theorem line_action (h : W.AllLines A s d v) (t : ℕ)
    (y : Tableau μ → ℂ) (onFiber : ∀ S, y S.val = W.ordinary s v (F.x S))
    (off : ∀ S, ¬ Extends V S → y S = 0)
    (i j : Fin m) (lo : F.rank.p (offset (sign d c) (A c).val t) ≤ i.val)
    (hi : j.val < F.rank.p (offset (sign d c) (A c).val (t+1)))
    (lt : i.val < j.val) (T : Tableau μ) :
    (∑ S, ((representation m).rep μ (swap i j) T S : ℂ) * y S) =
      ((sign d c).phase : ℂ) * y T := by
  have cap (l : ℕ) := (offset_le (sign d c) (A c).val l).trans_eq (A c).property
  have low := (F.rank.mono (Nat.zero_le _) (cap t)).trans lo
  have high := hi.trans_le (F.rank.mono (cap (t+1)) le_rfl)
  obtain ⟨u,hu⟩ := (F.rank.range_iff i).mpr ⟨low,lt.trans high⟩
  obtain ⟨w,hw⟩ := (F.rank.range_iff j).mpr ⟨low.trans lt.le,high⟩
  have ne : u ≠ w := fun e => (ne_of_lt (show i < j from lt)) (hu.symm.trans
    ((congrArg F.rank.interval.slot e).trans hw))
  rw [← hu] at lo
  rw [← hw] at hi
  rw [← hu,← hw] at lt ⊢
  have character := F.line_swap h t u w ne lo hi lt
  by_cases ht : Extends V T
  · have h := F.restrict_at u w ⟨T,ht⟩ (W.ordinary s v) y onFiber
    rw [character,Pi.smul_apply,smul_eq_mul,← onFiber] at h
    exact h.symm
  · rw [off T ht,mul_zero]
    apply Finset.sum_eq_zero
    intro S _
    by_cases nz : (representation m).rep μ (F.group u w) T S = 0
    · rw [nz,Complex.ofReal_zero,zero_mul]
    rw [off S (mt (F.extends_iff nz).mpr ht),mul_zero]

end Fiber
end Tile
end Fourier.Staircase.Sweep
