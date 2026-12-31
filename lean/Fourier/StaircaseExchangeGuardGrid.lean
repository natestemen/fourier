import Fourier.StaircaseExchangeBankGuard

/-!
# Open grids with only active arithmetic hypotheses

The branch bit for a real row is taken from the retained bank mask.
The same branch header and exact endpoint diagram are valid at each
successive cut. Every masked step is handled by the bypass circuitry.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Guard
open RectangleSchedule CliffordT

variable {ι : Type} [Fintype ι] {U V : ι → Frame}
    {m n c q d w N p r k : ℕ} {D : Processor m N p r n}
    {s : Array.Slot} {xs : List Array.Slot} {u v : Frame} {a : Frontier}
    {L : Alphabet D} (G : Guard m n c q d w L.empty) (z : ι ↪ Bits d)
    (P : ι → Panel m c q)

def Checked : {xs : List Array.Slot} → {U V : ι → Frame} →
    Lines m U xs V → Frontier → Prop
  | [], _, _, _, _ => True
  | i::ys, _, _, A, a => ∀ e : i ∈ Array.order c q, ∀ f, Adjacent (2*c) (unmasked c i) a f →
    (∀ j, G.Active (banks (P j)) i e ys a f (z j) (A.head j)) ∧ Checked A.tail f

private theorem next {H : Banks c} (path : Trail m u (s::xs) v)
    (live : path.labels = (s::xs).map (actual H)) :
    path.head.label = actual H s ∧ path.tail.labels = xs.map (actual H) := by
  cases path with
  | cons f p =>
    rw [Trail.labels,List.map_cons] at live
    exact List.cons.inj live

private theorem endpoint (f : Tick m u v) : u.geom = v.geom := by cases f <;> rfl

omit [Fintype ι] in
theorem answers {A : Lines m U xs V} (test : G.Checked z P A a)
    (suffix : xs <:+ Array.order c q) (y : Tracks (header P) m q a xs U)
    (keep : ∀ i, (P i).geom = (U i).geom)
    (live : ∀ i, (A i).labels = xs.map (actual (banks (P i)))) :
    G.board.Correct L (Prefix.inject z P w) (header P) A a := by
  induction xs generalizing U a with
  | nil => exact trivial
  | cons s xs ih =>
    rw [Checked] at test
    rw [Board.Correct]
    intro e f adj
    have pos : At (header P) s a f A.head := fun i =>
      ⟨slots e,adj,(y i).projected,(next (A i) (live i)).1⟩
    obtain ⟨now,later⟩ := test e f adj
    refine ⟨fun i => ?_,ih later ((List.suffix_cons _ _).trans suffix)
      (continueAt y pos) (fun i => (keep i).trans (endpoint (A.head i)))
      (fun i => (next (A i) (live i)).2)⟩
    have eq : Prefix.inject z P w i = Prefix.pack (banks (P i)) (shape m (U i).geom.right) (z i) w :=
      by rw [← keep i];rfl
    rw [eq]
    exact G.correct suffix (y i) (pos i) (now i)

def Valid := G.Checked z P (paths P) (initial (2*c) q)

def grid (test : G.Valid z P) (small : G.Small k) :
    Grid ι c q D (Prefix.size m c d w+file m c q)
      (Board.price m n (budget m n k)) (G.board.adapters.program D) :=
  G.board.compile L (Prefix.inject z P w) P
    (G.answers z P test (List.suffix_refl _) (fun i => beginAt (P i)) (fun _ => rfl)
      (fun i => (P i).labels)) (G.board_price small)

theorem charge : Board.price m n (budget m n k) = 30*k+182*(n+vertexSize m+1) := by
  unfold Board.price budget
  ring

end Fourier.Staircase.Exchange.OpenRun.Padding.Guard
