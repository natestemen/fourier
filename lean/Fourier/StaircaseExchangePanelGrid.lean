import Fourier.StaircaseExchangeLoad

/-!
# One pair of classical adapters per public slot

The tests are independent for each immutable header. The output
is a common list of Clifford+T gates for all headers. The logical
cut at each intermediate time, the physical tag and its two
embedding proofs are generated from the genuine path.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Exterior.Batch

variable {m N p r n t c q k : ℕ} {D : Processor m N p r n}
    {ι : Type} [Fintype ι] {U V : ι → Frame}

structure Adapters (m n t c q : ℕ) where
  first : Array.Slot → Circuit (n+(t+file m c q))
  last : Array.Slot → Circuit (n+(t+file m c q))

namespace Adapters

variable (a : Adapters m n t c q) (B : Alphabet D) (h : ι ↪ Bits t)
    {u v : Frame} {xs : List Array.Slot} {s : Array.Slot}

def program (D : Processor m N p r n) (s : Array.Slot) :=
  Hardware.framed (t+file m c q) D.word (a.first s) (a.last s)

def test (w : Bits t) : {u v : Frame} → {xs : List Array.Slot} → Trail m u xs v → Prop
  | _, _, [], .done _ => True
  | _, _, i::_, .cons f path =>
    B.enter c q w (a.first i) f ∧ B.leave c q w (a.last i) f ∧ test w path

theorem split (w : Bits t) (path : Trail m u (s::xs) v) (ok : a.test B w path) :
    B.enter c q w (a.first s) path.head ∧ B.leave c q w (a.last s) path.head ∧
      a.test B w path.tail := by cases path;exact ok

private theorem nil_sum (w : Bits t) (path : Trail m u [] v) (x : u.Data) :
    (∑ j, x j • ket (outer n m c q w j)) =
      ∑ j, path.run x j • ket (outer n m c q w j) := by cases path;rfl

theorem align (A : Lines m U xs V) (fit : Room m c q U) (ok : ∀ i, a.test B (h i) (A i))
    (price : ∀ s ∈ xs, (a.first s).length+(a.last s).length ≤ k) :
    Chain (fitted ι D (t+file m c q) k) (a.program D) A (place n h fit)
      (place n h (last_room fit A)) := by
  induction xs generalizing U with
  | nil =>
    rw [Chain]
    intro x
    rw [code_sum,code_sum]
    exact Finset.sum_congr rfl fun i _ => nil_sum (n := n) (c := c) (q := q) (h i) (A i) (x i)
  | cons s xs ih =>
    rw [Chain]
    have parts (i : ι) := a.split B (h i) (A i) (ok i)
    refine ⟨place n h (next_room fit A.head),?_,?_⟩
    · exact B.fitted_step h fit A.head (fun i => (parts i).1)
        (fun i => (parts i).2.1) (price _ List.mem_cons_self)
    · exact ih A.tail (next_room fit A.head) (fun i => (parts i).2.2)
        (fun j hj => price j (List.mem_cons_of_mem _ hj))

def grid (panels : ι → Panel m c q) (ok : ∀ i, a.test B (h i) (panels i).trail)
    (price : ∀ s ∈ Array.order c q, (a.first s).length+(a.last s).length ≤ k) :
    Grid ι c q D (t+file m c q) k (a.program D) where
  panel := panels
  left := place n h (fun i => Fits.start (panels i))
  right := place n h (last_room (fun i => Fits.start (panels i)) (paths panels))
  adapters := a.align B h (paths panels) _ ok price

end Adapters
end Fourier.Staircase.Exchange.OpenRun
