import Fourier.StaircaseActivePair

/-!
# Uniform active arithmetic for the full open rectangle

The only local checks are for a single pair of adjacent strips,
independent of either bank length, the panel address and the number
of cells. A single sign bit is copied into the retained label once
for each panel. Both sides of every active slot use that same bit.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Edge CliffordT

variable {ι : Type} {U V : ι → Frame} {m n c q d w k N p r : ℕ}
    {D : Processor m N p r n} {s : Array.Slot} {xs : List Array.Slot}
    {u v : Frame} {a b : Frontier} {B : Banks c}

def tagged (z : ι ↪ Bits d) (P : ι → Panel m c q) : ι ↪ Bits (d+1) where
  toFun i := Fin.cons (α := fun _ => Bool) (Port.vertical ((P i).geom.sign (col 0))) (z i)
  inj' := by
    intro i j e
    apply z.injective
    funext k
    simpa only [Fin.cons_succ] using congrFun e k.succ

structure Adapter (m n : ℕ) where
  before : Pair m n
  after : Pair m n

namespace Adapter
variable (A : Adapter m n) (L : Alphabet D)

/-- No bank or tape parameters occur in the correctness conditions. -/
structure Correct : Prop where
  enter : ∀ (S : Sweep.Site m) (z : S.Live) i,
    A.before.maps (boundary z) (old z i) (L.first S z i)
  leave : ∀ (S : Sweep.Site m) (z : S.Live) i,
    A.after.maps (boundary z) (new z i) (L.last S z i)

def arithmetic (c q d w : ℕ) : Arithmetic m n c q (d+1) w where
  first := A.before.place d w
  last := A.after.place d w

def price := A.before.price+A.after.price

theorem small (c q d w : ℕ) (bound : A.price ≤ k) :
    (A.arithmetic c q d w).Small k := by
  intro i e
  simp only [arithmetic,Pair.count]
  exact bound

variable (ok : A.Correct L)
include ok

theorem one (w : ℕ) (hs : s ∈ Array.order c q) (f : Tick m u v)
    (suffix : s::xs <:+ Array.order c q) (y : Track B q m a (s::xs) u)
    (h : Here B s a b f) (x : Bits (d+1)) (tag : x 0 = Port.vertical (u.geom.sign (col 0))) :
    (A.arithmetic c q d w).active L B s hs xs a b x f := by
  cases f with
  | idle => exact trivial
  | cell S =>
    have orient : x 0 = Port.vertical (S.geom.sign (col 0)) := tag
    have touch := at_suffix hs suffix
    constructor
    · intro z i
      apply Pair.answers
      rw [orient,sides_in h z y i,take_in h z touch (y.advance h).hits i]
      exact ok.enter S z i
    · intro z i
      apply Pair.answers
      rw [orient,sides_out h z y i,take_out h z touch i]
      exact ok.leave S z i

omit ok in
private theorem next (path : Trail m u (s::xs) v)
    (live : path.labels = (s::xs).map (actual B)) :
    path.head.label = actual B s ∧ path.tail.labels = xs.map (actual B) := by
  cases path with
  | cons f p =>
    rw [Trail.labels,List.map_cons] at live
    exact List.cons.inj live

omit ok in
private theorem same (f : Tick m u v) : u.geom = v.geom := by cases f <;> rfl

variable (z : ι ↪ Bits d) (P : ι → Panel m c q)

theorem along (w : ℕ) (T : Lines m U xs V) (suffix : xs <:+ Array.order c q)
    (y : Tracks (header P) m q a xs U) (keep : ∀ i, (P i).geom = (U i).geom)
    (live : ∀ i, (T i).labels = xs.map (actual (banks (P i)))) :
    (A.arithmetic c q d w).Answers L (tagged z P) P T a := by
  induction xs generalizing U a with
  | nil => exact trivial
  | cons s xs ih =>
    rw [Arithmetic.Answers]
    intro hs f adj
    have pos : At (header P) s a f T.head := fun i =>
      ⟨slots hs,adj,(y i).projected,(next (T i) (live i)).1⟩
    refine ⟨fun i => A.one L ok w hs (T.head i) suffix (y i) (pos i) _ ?_,
      ih T.tail ((List.suffix_cons _ _).trans suffix) (continueAt y pos)
        (fun i => (keep i).trans (same (T.head i))) (fun i => (next (T i) (live i)).2)⟩
    simp only [tagged,Function.Embedding.coeFn_mk,Fin.cons_zero,keep]

theorem valid (w : ℕ) :
    (A.arithmetic c q d w).Valid L (tagged z P) P :=
  A.along L ok z P w (paths P) (List.suffix_refl _) (fun i => beginAt (P i))
    (fun _ => rfl) (fun i => (P i).labels)

variable [Fintype ι]

def grid (t : ℕ) (bound : A.price ≤ jobLimit m N p t) (ok : A.Correct L) :
    Grid ι c q D (Prefix.size m c (d+1) (scratchWidth m n N p t)+file m c q)
      (Board.price m n (Guard.budget m n (jobLimit m N p t)))
      (((A.arithmetic c q d (scratchWidth m n N p t)).built L
        (A.small _ _ _ _ bound)).board.adapters.program D) :=
  (A.arithmetic _ _ _ _).grid L (A.small _ _ _ _ bound) (tagged z P) P (A.valid L ok z P _)

end Adapter
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
