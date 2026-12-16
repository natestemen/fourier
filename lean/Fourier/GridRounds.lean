import Fourier.GridBatch
import Fourier.GridRates

/-!
# Synchronized cuts for every size and every saved file

Transpose the family of dependent traces into a single list of rounds.
All branches see the same public address at each round. Their geometric
cuts and the number of positions hit by the exterior may differ.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Young Layout Strip Arbitrary

variable {n b : ℕ}

abbrev Site (b : ℕ) := Address b × Address b

def site (p : Task b) : Site b := (p.1.name,p.2.name)

def sites (b : ℕ) : List (Site b) :=
  (addresses b).flatMap fun j => (addresses b).map fun i => (i,j)

structure Position (n : ℕ) where
  path : Frontier
  pending : List Cell
  reach : Reachable n path pending

def entrance (sch : Schedule b) (small : n ≤ b) (m : Record n b) : Position n :=
  ⟨initial n n, (itinerary m).flatMap batch,
    (Reachable.start n).relist (rearranged sch small m)⟩

def exitPos (n : ℕ) : Position n :=
  ⟨finalPath n n,[],.of_ready (end_ready n)⟩

def Window.fromPos (W : Window n b) : Position n := ⟨_,_,W.reach⟩
def Window.toPos (W : Window n b) : Position n := ⟨_,_,W.finish⟩

inductive Remaining (m : Record n b) : Position n → List (Site b) → Prop
  | stop : Remaining m (exitPos n) []
  | more {xs : List (Site b)} (W : Window n b) (same : W.file = m)
      (tail : Remaining m W.toPos xs) : Remaining m W.fromPos (site W.task :: xs)

theorem from_trace (m : Record n b) {a f : Frontier} {ps : List (Task b)}
    (r : Trace n a ps f) (used : ps ⊆ itinerary m)
    (av : Reachable n a (ps.flatMap batch)) (last : f = finalPath n n) :
    Remaining m ⟨_,_,av⟩ (ps.map site) := by
  induction r with
  | nil => subst last; exact .stop
  | @step p ps f h t ih =>
    let W := firstWindow m h used av
    exact .more W rfl (ih ((List.tail_subset _).trans used) W.finish last)

theorem full_trace (sch : Schedule b) (small : n ≤ b) (m : Record n b) :
    Remaining m (entrance sch small m) (sites b) := by
  have order : (itinerary m).map site = sites b := fixed_order m
  rw [← order]
  exact from_trace m (plan sch small m) (List.Subset.refl _) _ rfl

abbrev Cuts (n b : ℕ) :=
  (d : Fin (n+1)) → Record d.val b → Position d.val

def startCuts (sch : Schedule b) (small : n ≤ b) : Cuts n b :=
  fun d => entrance sch (atSize small d)

def endCuts (n b : ℕ) : Cuts n b := fun d _ => exitPos d.val

structure Round (n b : ℕ) (k : Site b) where
  window : (d : Fin (n+1)) → Record d.val b → Window d.val b
  file : ∀ d m, (window d m).file = m
  address : ∀ d m, site (window d m).task = k

variable {k : Site b} {ks : List (Site b)}

namespace Round
variable (a : Round n b k)

def src : Cuts n b := fun d m => (a.window d m).fromPos
def dst : Cuts n b := fun d m => (a.window d m).toPos

theorem uniform (d : Fin (n+1)) (m : Record d.val b) :
    ((a.window d m).runs false,(a.window d m).runs true) = dimensions k :=
  (dimensions_at _).symm.trans (congrArg dimensions (a.address d m))

end Round

inductive Program (n b : ℕ) : Cuts n b → List (Site b) → Type
  | done : Program n b (endCuts n b) []
  | next {k ks} (a : Round n b k) (t : Program n b a.dst ks) :
      Program n b a.src (k::ks)

theorem Remaining.split {P : Position n} {m : Record n b} (h : Remaining m P (k::ks)) :
    ∃ W : Window n b, W.file = m ∧ site W.task = k ∧
      P = W.fromPos ∧ Remaining m W.toPos ks := by
  cases h with
  | more W same tail => exact ⟨W,same,rfl,rfl,tail⟩

theorem bundle {C : Cuts n b} (h : ∀ d m, Remaining m (C d m) ks) :
    Nonempty (Program n b C ks) := by
  induction ks generalizing C with
  | nil =>
    have e : C = endCuts n b := by
      funext d m
      have hh : ∀ P, Remaining m P [] → P = exitPos d.val := by
        intro P hp
        cases hp
        rfl
      exact hh _ (h d m)
    rw [e]
    exact ⟨.done⟩
  | cons k ks ih =>
    choose W file addr curr next using fun d m => (h d m).split
    let a : Round n b k := ⟨W,file,addr⟩
    have e : C = a.src := funext fun d => funext fun m => curr d m
    rw [e]
    exact ⟨.next a (ih (C := a.dst) next).some⟩

def program (sch : Schedule b) (small : n ≤ b) : Program n b (startCuts sch small) (sites b) :=
  (bundle fun d m => full_trace sch (atSize small d) m).some

end Fourier.RectangleSchedule.UnitGrid.Chunks
