import Fourier.StaircaseSweepBands
import Fourier.StaircaseSweepExecute

/-!
# Composing the larger rectangles

A plan now selects a shape for every interval. Its signed promise
refers to each reading line, independently of the other lines and
of the exterior bits retained by later rectangles.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open Contents Young Strip

variable {n b : ℕ} {a f : Frontier} {cs ds : List RectangleSchedule.Cell} {R : Partition n} {s d : Orientation}

abbrev Shapes (R : Partition n) := ∀ c X, R.has c X → Shape X.size

def WordSigned (B : Shapes R) (d : Orientation) (v : GroupN n → ℂ) :=
  ∀ c X (h : R.has c X) i, ∀ g : GroupN (Reading.length (sign d c) (B c X h).val i),
    (axis c).translate (X.slots.perm ((Reading.run (sign d c) (B c X h) i).embed g)) v =
      ((sign d c).character g : ℂ) • v

def pairShapes (B : Shapes R) (W : Tile n) (x : R.has false W.rows) (y : R.has true W.cols) :
    W.Shapes := fun c => B c (W.side c) (by cases c; exact x; exact y)

theorem lines_of_signed (B : Shapes R) (W : Tile n)
    (x : R.has false W.rows) (y : R.has true W.cols)
    {v : GroupN n → ℂ} (ok : WordSigned B d v) :
    W.AllLines (pairShapes B W x y) s d (anyCut s W.reach v) := by
  intro c i g
  have member : R.has c (W.side c) := by cases c; exact x; exact y
  rw [Slots.anyCarrier_at,← map_smul]
  exact congrArg (anyCut s W.reach) (ok c (W.side c) member i g)

namespace Plan

def bands (B : Shapes R) (s d : Orientation) :
    {a : Frontier} → {cs : List RectangleSchedule.Cell} → Plan R f ds a cs →
      Space s a cs →ₗ[ℂ] Space s f ds
  | _,_,.done e => (wire s f e).toLinearMap
  | _,_,.next W x y _ order tail =>
    (tail.bands B s d).comp
      ((W.bundled (pairShapes B W x y) s d).comp (wire s W.entry order).toLinearMap)

theorem bands_eq (P : Plan R f ds a cs) (B : Shapes R)
    (av : Reachable n a cs) (fv : Reachable n f ds)
    {v : GroupN n → ℂ} (ok : WordSigned B d v) :
    P.bands B s d (anyCut s av v) = anyCut s fv v := by
  induction P with
  | done e => exact relist av fv e v
  | next W row col busy order tail ih =>
    simp only [bands,LinearMap.comp_apply,LinearEquiv.coe_coe]
    rw [relist av W.reach order v,W.bundled_eq (lines_of_signed B W row col ok)]
    have h : W.ordinary s (anyCut s W.reach v) = anyCut s W.finish v :=
      transfer_apply s W.reach W.route (List.Perm.refl _) v
    rw [h]
    exact ih W.finish

end Plan

namespace Layout
open Cut.Axes
variable (D : Layout n b)

theorem signed (d : Orientation) {v : GroupN n → ℂ}
    (ok : Signed D.file (directions d) (atFile s D.file) (anyCut s D.branch.reached v)) :
    WordSigned D.label d v := by
  intro c X h
  obtain ⟨A,rfl⟩ := h
  rw [label_at]
  intro i g
  have e := ok.2 (c,A.block) _ (D.selected _) A.band A.bounded i g
  rw [Cut.Axes.carrier s D.file _ _ (D.selected _) A.band,Slots.anyCarrier_at,← map_smul] at e
  exact (anyCut s D.branch.reached).injective e

theorem prepared (d : Orientation) {v : GroupN n → ℂ}
    (ok : Signed D.file (directions d) (orig n b) v) :
    WordSigned D.label d (Cut.input D.branch.image D.branch.domain v) := by
  apply D.signed (s := .horizontal)
  constructor
  · intro p ha
    obtain ⟨a,h⟩ := D.full p
    simp [ha] at h
  intro p a ha j hj i g
  apply (D.branch.atBand_across .horizontal (embed n false p) (embed n true p) (b/M) a.1 j hj
    ((Reading.run (directions d p j) (Reading.diagram a.1 j) i).embed g) v).trans
  exact (congrArg (D.branch.left .horizontal) (ok.2 p a ha j hj i g)).trans (map_smul _ _ _)

theorem prefix_exists :
    Nonempty (Plan D.coarse D.branch.seam D.branch.keys.after (initial n n) (cells n n)) := by
  obtain ⟨cs,e,p⟩ := D.branch.reached
  have eq := (List.perm_append_right_iff _).mp (D.branch.keys.all.symm.trans e)
  exact Partition.tile (.start n) p e (D.whole_strict.perm eq) D.whole_weak

def front := D.prefix_exists.some

def back : Plan D.coarse (finalPath n n) [] D.branch.seam D.branch.keys.after :=
  (Partition.tile D.branch.reached D.branch.tail (by rw [List.append_nil]) D.whole_weak
    (Partition.empty _)).some

end Layout
end Fourier.Staircase.Sweep
