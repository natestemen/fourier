import Fourier.SingletonReflection

/-!
# A completed column band acts locally at every subsequent public cut

Once every cell in a band of columns has been crossed, its boundary
operators are the skew Young matrices on those consecutive column steps.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slots
open Edge Geometry Young Strip Carrier.Circuit

variable {n j k i : ℕ} {a b : Frontier} {cs : List Cell}
    (A : Slots n k) (s : Orientation) (g : GroupN k)

def Done (a : Frontier) (cs : List Cell) : Prop :=
  ∀ (av : Ready n n a cs) (v : (grid s).Cut a cs → ℂ),
    A.carrier .columns s av g v = (A.columnKernel s g).act v

theorem done_end : A.Done s g (finalPath n n) [] := by
  have h : A.Done s g (seam n n n) (remainingColumns n n n) := fun _ => A.column_full s g
  simpa [seam,remainingColumns,finalPath] using h

theorem done_before {c : Cell} (adj : Adjacent n c a b) (later : A.offset+k ≤ c.2)
    (done : A.Done s g b cs) : A.Done s g a (c::cs) := by
  intro av v
  let z := splits (signs s n) av adj
  have lo := av.fresh.1
  have far : (A.columnKernel s g).Away c (vertex n c) :=
    ⟨rfl,Or.inr (show A.offset+k < n-c.1+c.2 by omega)⟩
  apply Function.LeftInverse.injective (f := z.layer) (g := z.back) z.left_inverse
  rw [show z.layer (A.carrier .columns s av g v) = _ from
    (A.natural .columns s av adj g v).symm,done (av.advance adj),
    show z.layer ((A.columnKernel s g).act v) = _ from
      BandKernel.commute_cell (signs s n) av adj far v]

theorem done (p : Route n a cs (finalPath n n)) (later : ∀ c ∈ cs, A.offset+k ≤ c.2) :
    A.Done s g a cs := by
  generalize h : finalPath n n = d at p
  induction p with
  | nil => subst_vars; exact A.done_end s g
  | cons adj _ ih =>
    exact A.done_before s g adj (later _ List.mem_cons_self)
      (ih (fun _ he => later _ (List.mem_cons_of_mem _ he)) h)

theorem column_done (av : Ready n n a cs) (later : ∀ c ∈ cs, A.offset+k ≤ c.2)
    (v : (grid s).Cut a cs → ℂ) :
    A.carrier .columns s av g v = (A.columnKernel s g).act v :=
  A.done s g av.remaining later av v

theorem column_prefix_straight (hj : j ≤ n) (before : A.offset+k ≤ j)
    (v : State s n j → ℂ) :
    A.carrier .columns s (seam_ready n hj) g v = (A.columnKernel s g).act v :=
  A.column_done s g _ (fun _ h => before.trans (remaining_mem.mp h).2.1) v

theorem column_prefix (hj : j < n) (hi : i ≤ n) (before : A.offset+k ≤ j)
    (v : (grid s).Cut (frontier n n i j) (unspent n i j) → ℂ) :
    A.carrier .columns s (frontier_ready hj hi) g v = (A.columnKernel s g).act v := by
  apply A.column_done
  intro c hc
  rcases List.mem_append.mp hc with hc|hc
  · obtain ⟨r,_,rfl⟩ := List.mem_map.mp hc
    exact before
  · exact before.trans ((Nat.le_succ _).trans (remaining_mem.mp hc).2.1)

end Fourier.RectangleSchedule.UnitGrid.Slots
