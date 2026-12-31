import Fourier.StaircaseActiveChecks

/-!
# Reindexing the two open words at a common row count

At a cut the input uses the order `xs ++ ys` and the output uses
`ys ++ xs`. These arithmetic presentations of the dimensions need
not be definitionally equal. Coordinates are transported here
without introducing any change of basis.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel

structure View (m c q a : ℕ) where
  geom : Geometry
  lo : ℕ
  hi : ℕ
  low : lo ≤ c
  high : hi ≤ c
  rows : lo+hi = a
  signs : geom.Opposite a q
  size : geom.rank q ≤ m
  balance : geom.rank q = rowRank geom a

namespace View
variable {m c q a : ℕ} (V : View m c q a)

def panel : Panel m c q where
  geom := V.geom
  lo := V.lo
  hi := V.hi
  first := V.low
  last := V.high
  signs := V.rows.symm ▸ V.signs
  size := V.size
  balance := V.rows.symm ▸ V.balance

abbrev Start := V.geom.OpenInput a q
abbrev Finish := V.geom.OpenOutput a q

def fromStart : V.Start ≃ V.panel.beginAt.Key :=
  Equiv.cast (congrArg (fun j => V.geom.OpenInput j q) V.rows.symm)

def fromFinish : V.Finish ≃ V.panel.finish.Key :=
  Equiv.cast (congrArg (fun j => V.geom.OpenOutput j q) V.rows.symm)

def before (f : V.Start → ℂ) : V.panel.beginAt.Data := f ∘ V.fromStart.symm

def after (f : V.Finish → ℂ) : V.panel.finish.Data := f ∘ V.fromFinish.symm

theorem bank (i j : ℕ) (x : V.Start) :
    Pending.bank c q i j (V.fromStart x).bits = Pending.bank c q i j x.bits := by
  rcases V with ⟨g,l,h,hl,hh,rfl,t,d,b⟩
  rfl

theorem apply (f : V.Start → ℂ) :
    rectangle V.panel.signs (V.before f) = V.after (rectangle V.signs f) := by
  rcases V with ⟨g,l,h,hl,hh,rfl,t,d,b⟩
  rfl

theorem pull (f : V.Finish → ℂ) :
    (rectangle V.panel.signs).symm (V.after f) =
      V.before ((rectangle V.signs).symm f) := by
  rcases V with ⟨g,l,h,hl,hh,rfl,t,d,b⟩
  rfl

def of_port {g : Geometry} {n k N : ℕ} (p : Primary.Port g a q N n k)
    (s : N ≤ m) (l h : ℕ) (hl : l ≤ c) (hh : h ≤ c) (e : l+h = a) : View m c q a :=
  ⟨g,l,h,hl,hh,e,p.signs,p.total.le.trans s,p.last⟩

end View

variable {ι : Type} {m c q : ℕ} {a : ι → ℕ} (V : ∀ i, View m c q (a i))

def panels (V : ∀ i, View m c q (a i)) := fun i => (V i).panel

def before (V : ∀ i, View m c q (a i)) (f : ∀ i, (V i).Start → ℂ) :
    Source (panels V) := fun i => (V i).before (f i)

def after (V : ∀ i, View m c q (a i)) (f : ∀ i, (V i).Finish → ℂ) :
    Target (panels V) := fun i => (V i).after (f i)

theorem ready (f : ∀ i, (V i).Start → ℂ) :
    transform (panels V) (before V f) = after V (fun i => rectangle (V i).signs (f i)) :=
  funext fun i => (V i).apply (f i)

theorem returned (f : ∀ i, (V i).Finish → ℂ) :
    inverse (panels V) (after V f) = before V (fun i => (rectangle (V i).signs).symm (f i)) :=
  funext fun i => (V i).pull (f i)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
