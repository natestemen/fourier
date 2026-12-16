import Fourier.SingletonMarks

/-!
# A physical skew-word kernel at common reach

The input to the kernel consists of the two geometric paths within the
band and their shared endpoints. The active rank permutation is read from
the non-flat steps. Its entries use the actual added cell contents.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Contents Young Strip Young.PieriDetour Young.StripSeed Young.Cut.Panel

variable {s : Orientation} {n j t : ℕ}

def difference (R S : YoungDiagram) : Contents.Cell :=
  if h : ∃ p, Adds R S p then h.choose else (0,0)

theorem difference_eq {R S : YoungDiagram} {p : Contents.Cell} (e : Adds R S p) :
    difference R S = p := by
  have h : ∃ q, Adds R S q := ⟨p,e⟩
  rw [difference,dif_pos h]
  have em := h.choose_spec.mem
  rw [e.cells,Finset.mem_insert] at em
  exact em.resolve_right h.choose_spec.fresh

theorem row_path (X : State s n j) (ht : t ≤ n) :
    path (word X).2.1 (rowCut X t) = X.shape (n-t+j) := by
  obtain ⟨he,h⟩ := row_read X ht
  rw [rowCut,path_at _ he,h]

theorem col_path (X : State s n j) (ht : t ≤ j) :
    path (word X).2.2 t = X.shape t := by
  obtain ⟨he,h⟩ := column_read X ht
  have eq : (X.shape t).card = t := (X.rank_at ht).trans (rank_eq s t)
  rw [← eq,path_at _ he,h,eq]

theorem row_box (hj : j ≤ n) (X : State s n j) (i : Fin ((grid s).rank j))
    (ht : t < n) (hi : (Young.Cut.slot (mask hj X) i).val = t) :
    difference (X.shape (n-t+j)) (X.shape (n-(t+1)+j)) = (word X).2.1.box i := by
  have h := (active_slot hj X ht i).mp hi
  have le := row_small X ht
  rw [← row_path X ht.le,← row_path X (Nat.succ_le_of_lt ht),
    show rowCut X t = i.val by unfold rowCut;omega,
    show rowCut X (t+1) = i.val+1 by unfold rowCut;omega]
  exact difference_eq (path_adds _ i.isLt)

theorem col_box (X : State s n j) (i : Fin ((grid s).rank j)) :
    difference (X.shape i.val) (X.shape (i.val+1)) = (word X).2.2.box i := by
  have lt := i.isLt.trans_eq (rank_eq s j)
  rw [← col_path X lt.le,← col_path X (Nat.succ_le_of_lt lt)]
  exact difference_eq (path_adds _ i.isLt)

structure RowBand (s : Orientation) (n j : ℕ) where
  a : ℕ
  b : ℕ
  valid : a ≤ b
  fit : b ≤ n
  reach : j ≤ n
  p : GroupN (Total s n j)
  support : Supported p a b

namespace RowBand
variable (B : RowBand s n j)

abbrev Shapes := ℕ → YoungDiagram

def activeAt (F : Shapes) (r i : ℕ) :=
  B.a ≤ i ∧ i < B.b ∧ (F (n-i+j)).card ≤ r ∧ r < (F (n-(i+1)+j)).card

def locate (F : Shapes) (r : ℕ) :=
  if h : ∃ i, B.activeAt F r i then h.choose else 0

def letter (F : Shapes) (r : ℕ) : ℝ :=
  let i := B.locate F r
  content (difference (F (n-i+j)) (F (n-(i+1)+j)))

def Ranks (G F : Shapes) (z : ℕ) {h : ℕ} (u : GroupN h) :=
  ∀ i : Fin h, B.locate G (z+(u i).val) = image B.p (B.locate F (z+i.val))

def evaluate (G F : Shapes) (z h : ℕ) : ℂ :=
  if e : ∃ u : GroupN h, B.Ranks G F z u then
    Skew.entry e.choose (fun i => B.letter G (z+i.val)) (fun i => B.letter F (z+i.val))
  else 0

def kernel : BandKernel where
  lo := n-B.b+j
  hi := n-B.a+j
  rename := renameRows B.p
  weight G F := B.evaluate G F (F (n-B.a+j)).card ((F (n-B.b+j)).card - (F (n-B.a+j)).card)

def trace (X : State s n j) := B.kernel.view X.shape

theorem trace_at (X : State s n j) (lo : B.a ≤ t) (hi : t ≤ B.b) :
    B.trace X (n-t+j) = X.shape (n-t+j) := by
  rw [trace,BandKernel.view,if_pos]
  simp only [kernel]
  omega

theorem occupied (X : State s n j) (r : Fin ((grid s).rank j))
    (lo : B.a ≤ t) (hi : t < B.b) :
    B.activeAt (B.trace X) r.val t ↔ (Young.Cut.slot (mask B.reach X) r).val = t := by
  rw [activeAt,B.trace_at X lo hi.le,B.trace_at X (lo.trans (Nat.le_succ _)) hi,
    active_slot B.reach X (hi.trans_le B.fit),and_iff_right lo,and_iff_right hi]

theorem in_band (X : State s n j) (r : Fin ((grid s).rank j)) :
    (rowCut X B.a ≤ r.val ∧ r.val < rowCut X B.b) ↔
    (B.a ≤ (Young.Cut.slot (mask B.reach X) r).val ∧
      (Young.Cut.slot (mask B.reach X) r).val < B.b) := by
  rw [← prior_eq B.reach X (B.valid.trans B.fit),← prior_eq B.reach X B.fit,
    ← not_lt,prior_iff (Young.Cut.slots_increasing _),not_lt,
    prior_iff (Young.Cut.slots_increasing _)]

theorem locate_eq (X : State s n j) (r : Fin ((grid s).rank j))
    (hr : rowCut X B.a ≤ r.val ∧ r.val < rowCut X B.b) :
    B.locate (B.trace X) r.val = (Young.Cut.slot (mask B.reach X) r).val := by
  obtain ⟨lo,hi⟩ := (B.in_band X r).mp hr
  have h : ∃ i, B.activeAt (B.trace X) r.val i := ⟨_,(B.occupied X r lo hi).mpr rfl⟩
  rw [locate,dif_pos h]
  exact ((B.occupied X r h.choose_spec.1 h.choose_spec.2.1).mp h.choose_spec).symm

theorem letter_eq (X : State s n j) (r : Fin ((grid s).rank j))
    (hr : rowCut X B.a ≤ r.val ∧ r.val < rowCut X B.b) :
    B.letter (B.trace X) r.val = eigen (word X).1 (word X).2.1 r := by
  obtain ⟨lo,hi⟩ := (B.in_band X r).mp hr
  simp only [letter,B.locate_eq X r hr,B.trace_at X lo hi.le,
    B.trace_at X (lo.trans (Nat.le_succ _)) hi,row_box B.reach X r (hi.trans_le B.fit) rfl]
  rfl

def span (X : State s n j) := rowCut X B.b - rowCut X B.a

def interval (X : State s n j) : Interval ((grid s).rank j) (B.span X) :=
  band (rowCut X B.a) ((grid s).rank j) (B.span X)
    (by
      have le := rowCut_mono X B.valid
      have h : rowCut X B.b ≤ (grid s).rank j := (row_read X B.fit).choose
      unfold span
      omega)

theorem slot_inside (X : State s n j) (i : Fin (B.span X)) :
    rowCut X B.a ≤ ((B.interval X).slot i).val ∧ ((B.interval X).slot i).val < rowCut X B.b := by
  have := i.isLt
  simp only [interval,band,span] at *
  omega

theorem slot_range (X : State s n j) (i : Fin ((grid s).rank j)) :
    i ∈ Set.range (B.interval X).slot ↔ rowCut X B.a ≤ i.val ∧ i.val < rowCut X B.b := by
  refine ⟨?_,fun h => ?_⟩
  · rintro ⟨u,rfl⟩
    exact B.slot_inside X u
  · exact ⟨⟨i.val-rowCut X B.a,by unfold span;omega⟩,Fin.ext (Nat.add_sub_of_le h.1)⟩

def induced (X : State s n j) : GroupN (B.span X) :=
  ((physical_rank B.reach B.support B.valid B.fit X).localize
    (rowCut_mono X B.valid) (row_read X B.fit).choose).choose

theorem induced_eq (X : State s n j) :
    (B.interval X).embed (B.induced X) = Young.Cut.rank B.p (mask B.reach X) :=
  ((physical_rank B.reach B.support B.valid B.fit X).localize
    (rowCut_mono X B.valid) (row_read X B.fit).choose).choose_spec

theorem cuts_stable (X Y : State s n j)
    (h : mask B.reach Y = Young.Cut.move B.p (mask B.reach X)) (ht : t ≤ n)
    (out : t ≤ B.a ∨ B.b ≤ t) : rowCut Y t = rowCut X t := by
  rw [← prior_eq B.reach Y ht,← prior_eq B.reach X ht,h,prior_stable B.support _ out]

theorem slot_other (X Y : State s n j)
    (h : mask B.reach Y = Young.Cut.move B.p (mask B.reach X)) (i : Fin (B.span X)) :
    rowCut Y B.a ≤ ((B.interval X).slot i).val ∧ ((B.interval X).slot i).val < rowCut Y B.b := by
  rw [B.cuts_stable X Y h (B.valid.trans B.fit) (Or.inl le_rfl),
    B.cuts_stable X Y h B.fit (Or.inr le_rfl)]
  exact B.slot_inside X i

theorem induced_ranks (X Y : State s n j)
    (h : mask B.reach Y = Young.Cut.move B.p (mask B.reach X)) (u : GroupN (B.span X)) :
    B.Ranks (B.trace Y) (B.trace X) (rowCut X B.a) u ↔ u = B.induced X := by
  have rel (i : Fin (B.span X)) :
      B.locate (B.trace Y) (rowCut X B.a + (u i).val) =
          image B.p (B.locate (B.trace X) (rowCut X B.a + i.val)) ↔
        u i = B.induced X i := by
    let A := B.interval X
    change B.locate _ (A.slot (u i)).val = image B.p (B.locate _ (A.slot i).val) ↔ _
    rw [B.locate_eq Y _ (B.slot_other X Y h (u i)),B.locate_eq X _ (B.slot_inside X i),
      h,image_at,← Young.Cut.move_active]
    have act : Young.Cut.rank B.p (mask B.reach X) (A.slot i) = A.slot (B.induced X i) := by
      rw [← B.induced_eq X]
      exact Equiv.Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) i
    rw [act,Fin.val_inj,(Young.Cut.slots_increasing _).injective.eq_iff,A.inj.eq_iff]
  exact ⟨fun e => Equiv.ext (fun i => (rel i).mp (e i)),fun e i => (rel i).mpr
    (congrArg (fun f : GroupN _ => f i) e)⟩

theorem weight_eq (X Y : State s n j)
    (h : mask B.reach Y = Young.Cut.move B.p (mask B.reach X)) :
    B.kernel.weight (B.trace Y) (B.trace X) =
      (Skew.entry (B.induced X)
        (eigen (word Y).1 (word Y).2.1 ∘ (B.interval X).slot)
        (eigen (word X).1 (word X).2.1 ∘ (B.interval X).slot) : ℂ) := by
  change B.evaluate _ _ ((B.trace X) (n-B.a+j)).card
    (((B.trace X) (n-B.b+j)).card - ((B.trace X) (n-B.a+j)).card) = _
  rw [B.trace_at X le_rfl B.valid,B.trace_at X B.valid le_rfl]
  change B.evaluate _ _ (rowCut X B.a) (B.span X) = _
  have e : ∃ u : GroupN (B.span X), B.Ranks (B.trace Y) (B.trace X) (rowCut X B.a) u :=
    ⟨_,(B.induced_ranks X Y h _).mpr rfl⟩
  rw [evaluate,dif_pos e,(B.induced_ranks X Y h _).mp e.choose_spec]
  have hY : (fun i : Fin (B.span X) => B.letter (B.trace Y) (rowCut X B.a+i.val)) =
      eigen (word Y).1 (word Y).2.1 ∘ (B.interval X).slot :=
    funext (fun i => B.letter_eq Y ((B.interval X).slot i) (B.slot_other X Y h i))
  have hX : (fun i : Fin (B.span X) => B.letter (B.trace X) (rowCut X B.a+i.val)) =
      eigen (word X).1 (word X).2.1 ∘ (B.interval X).slot :=
    funext (fun i => B.letter_eq X ((B.interval X).slot i) (B.slot_inside X i))
  rw [hY,hX]

end RowBand
end Fourier.RectangleSchedule.UnitGrid
