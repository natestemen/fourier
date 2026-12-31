import Fourier.StaircaseExchangeFrame

/-!
# Open paths padded to two public row banks

The path lives on the exact changing cut basis at each clock cycle.
Erasing a masked operation leaves the whole cut, including pending
bits, unchanged. Erasing the masks from a trail recovers the signed
rectangle product on arbitrary data.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.Geometry

inductive Trail (m : ℕ) : Frame → List Array.Slot → Frame → Type
  | done (a : Frame) : Trail m a [] a
  | cons {a b d s xs} (first : Tick m a b) (tail : Trail m b xs d) : Trail m a (s::xs) d

namespace Trail
variable {m : ℕ} {a b d : Frame} {s : Array.Slot} {xs : List Array.Slot}

def labels : {a b : Frame} → {xs : List Array.Slot} → Trail m a xs b → List (Option Cell)
  | _, _, _, done _ => []
  | _, _, _, cons w t => w.label :: t.labels

def run : {a b : Frame} → {xs : List Array.Slot} → Trail m a xs b → a.Data → b.Data
  | _, _, _, done _ => id
  | _, _, _, cons w t => fun x => t.run (w.step x)

theorem preserve (t : Trail m a xs b) (x : a.Data) : b.mass (t.run x) = a.mass x := by
  induction t with
  | done => rfl
  | cons w t ih => exact (ih (w.step x)).trans (w.preserve x)

def mid : Trail m a (s::xs) b → Frame
  | .cons (b := f) _ _ => f

def head (t : Trail m a (s::xs) b) : Tick m a t.mid := by cases t;assumption

def tail (t : Trail m a (s::xs) b) : Trail m t.mid xs b := by cases t;assumption

theorem next (t : Trail m a (s::xs) b) (x : a.Data) :
    t.run x = t.tail.run (t.head.step x) := by cases t;rfl

theorem of_path {g : Geometry} {l r q : ℕ} {a f : Frontier} {cs : List Cell}
    (mixed : g.Opposite (l+r) q) (cap : g.rank q ≤ m)
    (path : Path (l+r) q a cs f) (filtered : xs.filterMap (Array.active l r) = cs) :
    ∃ t : Trail m ⟨g,a,cs⟩ xs ⟨g,f,[]⟩,
      t.labels = xs.map (Array.active l r) ∧
      ∀ x, t.run x = path.product (compressed (splits mixed)) x := by
  induction xs generalizing a cs with
  | nil =>
    subst cs
    cases path
    exact ⟨.done _,rfl,fun _ => rfl⟩
  | cons s xs ih =>
    rw [List.filterMap_cons] at filtered
    cases e : Array.active l r s with
    | none =>
      rw [e] at filtered
      obtain ⟨t,lab,act⟩ := ih path filtered
      exact ⟨.cons (.idle _) t,by rw [labels,List.map_cons,lab,e];rfl,act⟩
    | some c =>
      rw [e] at filtered
      subst cs
      cases path with
      | cons av adj rest =>
        obtain ⟨t,lab,act⟩ := ih rest rfl
        let S : Sweep.Site m := ⟨g,l+r,q,mixed,_,_,c,_,av,adj,cap⟩
        exact ⟨.cons (.cell S) t,by rw [labels,List.map_cons,e];exact congrArg (List.cons (some c)) lab,fun x => act ((Tick.cell S).step x)⟩

end Trail
end Fourier.Staircase.Exchange.OpenRun
