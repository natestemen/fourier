import Fourier.StaircaseExchangeTrail

/-!
# Loading a padded open path from a real pair of words

The bank bounds are independent of the endpoint. The second word
starts at the actual length of the first, even when that word is empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel Primary

structure Panel (m c q : ℕ) where
  geom : Geometry
  lo : ℕ
  hi : ℕ
  first : lo ≤ c
  last : hi ≤ c
  signs : geom.Opposite (lo+hi) q
  size : geom.rank q ≤ m
  balance : geom.rank q = rowRank geom (lo+hi)

namespace Panel
variable {m c q n k : ℕ} (A : Panel m c q)

def rows := A.lo+A.hi
def beginAt : Frame := ⟨A.geom,initial A.rows q,cells A.rows q⟩
def finish : Frame := ⟨A.geom,finalPath A.rows q,[]⟩

private theorem build : ∃ t : Trail m A.beginAt (Array.order c q) A.finish,
    t.labels = (Array.order c q).map (Array.active A.lo A.hi) ∧
    ∀ x, t.run x = rectangle A.signs x :=
  Trail.of_path A.signs A.size (schedule _ _) (Array.order_filter A.first A.last _)

def trail := A.build.choose

theorem labels : A.trail.labels = (Array.order c q).map (Array.active A.lo A.hi) :=
  A.build.choose_spec.1

theorem action (x : A.beginAt.Data) : A.trail.run x = rectangle A.signs x :=
  A.build.choose_spec.2 x

theorem inverse (y : A.finish.Data) :
    A.trail.run ((rectangle A.signs).symm y) = y :=
  (A.action _).trans (rectangle_surjective _ y)

theorem spectators (x : A.geom.Ends × A.beginAt.Key → ℂ) (z : A.geom.Ends) :
    A.trail.run (fun i => x (z,i)) = fun j => onEnds A.signs x (z,j) :=
  A.action _

def of_words (V : Series (n+k) q) (start : V.cut 0 = n) (D : YoungDiagram)
    (x y : List ℕ) (first : x.length ≤ c) (last : y.length ≤ c)
    (total : D.card + (x++y).sum = n+k) (size : n+k ≤ m) : Panel m c q where
  geom := joint V D (x++y)
  lo := x.length
  hi := y.length
  first := first
  last := last
  signs := List.length_append ▸ (port V start D _ total).signs
  size := (port V start D _ total).total.le.trans size
  balance := List.length_append ▸ (port V start D _ total).last

end Panel
end Fourier.Staircase.Exchange.OpenRun
