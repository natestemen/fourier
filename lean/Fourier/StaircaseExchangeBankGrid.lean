import Fourier.StaircaseExchangeBankRow

/-!
# Compiling the array with fixed public addresses

Both directions of a physical virtual tie can use this construction.
The proofs of the changing physical layouts and all the coherent
operator estimates follow solely from the pointwise label tests.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule CliffordT Exterior.Batch

variable {ι : Type} [Fintype ι] {U V : ι → Frame}
    {c m q n t N p r k : ℕ} {D : Processor m N p r n} {a b : Frontier}
    {B : ι → Banks c} {xs : List Array.Slot} {cs : List Cell}

def Tests (B : ι → Banks c) (L : Alphabet D) (h : ι ↪ Bits t) (G : Adapters m n t c q) :
    {xs : List Array.Slot} → {U V : ι → Frame} → Lines m U xs V → Frontier → Prop
  | [], _, _, _, _ => True
  | s::ys, _, _, A, a => ∀ f, Adjacent (2*c) (unmasked c s) a f →
    (∀ i, read L (B i) q s ys a f (h i) (G.first s) (G.last s) (A.head i)) ∧
      Tests B L h G A.tail f

private theorem parts {u v : Frame} {H : Banks c} {s : Array.Slot}
    (path : Trail m u (s::xs) v) (live : path.labels = (s::xs).map (actual H)) :
    path.head.label = actual H s ∧ path.tail.labels = xs.map (actual H) := by
  cases path with
  | cons w p =>
    rw [Trail.labels,List.map_cons] at live
    exact List.cons.inj live

private theorem finish {u v : Frame} {H : Banks c} (y : Track H q m a [] u)
    (path : Trail m u [] v) : Track H q m a [] v := by cases path;exact y

private theorem same {u v : Frame} (H : Banks c) (h : Bits t) (path : Trail m u [] v)
    (x : u.Data) :
    (∑ j, x j • ket (start n H q m a [] h j)) =
      ∑ j, path.run x j • ket (start n H q m a [] h j) := by cases path;rfl

variable (L : Alphabet D) (h : ι ↪ Bits t) (G : Adapters m n t c q)

theorem align (A : Lines m U xs V) (path : Path (2*c) q a cs b)
    (atStart : Tracks B m q a xs U)
    (live : ∀ i, (A i).labels = xs.map (actual (B i)))
    (publicOrder : xs.map (unmasked c) = cs) (small : ∀ s ∈ xs, s.index < c)
    (ok : Tests B L h G A a)
    (cost : ∀ s ∈ xs, (G.first s).length+(G.last s).length ≤ k) :
    ∃ y : Tracks B m q b [] V,
    Chain (fitted ι D (t+file m c q) k) (G.program D) A
      (layout n h atStart) (layout n h y) := by
  induction xs generalizing U a cs with
  | nil =>
    subst cs
    cases path
    refine ⟨fun i => finish (atStart i) (A i),?_⟩
    rw [Chain]
    intro x
    rw [code_sum,code_sum]
    exact Finset.sum_congr rfl fun i _ => same (a := b) (q := q) (n := n) (B i) (h i) (A i) (x i)
  | cons s xs ih =>
    rw [List.map_cons] at publicOrder
    subst cs
    cases path with
    | cons av next rest =>
      have e (i : ι) : (A.head i).label = actual (B i) s ∧
          (A.tail i).labels = xs.map (actual (B i)) := parts (A i) (live i)
      have pos : At B s a _ A.head :=
        fun i => ⟨small _ List.mem_cons_self,next,(atStart i).projected,(e i).1⟩
      rw [Tests] at ok
      obtain ⟨here,later⟩ := ok _ next
      obtain ⟨y,link⟩ := ih A.tail rest (continueAt atStart pos) (fun i => (e i).2) rfl
        (fun _ h => small _ (List.mem_cons_of_mem _ h)) later
        (fun _ h => cost _ (List.mem_cons_of_mem _ h))
      refine ⟨y,?_⟩
      rw [Chain]
      exact ⟨_,slot h atStart pos here (cost _ List.mem_cons_self),link⟩

variable (P : ι → Panel m c q)

def header := fun i => banks (P i)

def grid (ok : Tests (header P) L h G (paths P) (initial (2*c) q))
    (cost : ∀ s ∈ Array.order c q, (G.first s).length+(G.last s).length ≤ k) :
    Grid ι c q D (t+file m c q) k (G.program D) :=
  let startAt : Tracks (header P) m q (initial (2*c) q) (Array.order c q)
      (fun i => (P i).beginAt) := fun i => beginAt (P i)
  let proof := align L h G (paths P) (schedule (2*c) q) startAt
    (fun i => (P i).labels) (order c q) (fun _ e => slots e) ok cost
  ⟨P,layout n h startAt,layout n h proof.choose,proof.choose_spec⟩

end Fourier.Staircase.Exchange.OpenRun.Padding
