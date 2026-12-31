import Fourier.StaircaseExchangeSocketPair

/-!
# Open rectangle compiler from active Boolean answers

The hypotheses below are evaluated entirely on the active cells.
The resulting grid includes every dummy row and its cleanup.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Arithmetic
open RectangleSchedule RectangleSchedule.Geometry CliffordT

variable {ι : Type} [Fintype ι] {U V : ι → Frame}
    {m n c q d w N p r k : ℕ} {D : Processor m N p r n}
    {xs : List Array.Slot} {u v : Frame}
    (J : Arithmetic m n c q d w) (L : Alphabet D) (z : ι ↪ Bits d) (P : ι → Panel m c q)

def active (B : Banks c) (s : Array.Slot) (hs : s ∈ Array.order c q)
    (xs : List Array.Slot) (a b : Frontier) (x : Bits d) : Tick m u v → Prop
  | .cell S =>
    (∀ (t : S.Live) i, (J.first s hs).Answers B (shape m S.geom.right) x
      (record B q m a (s::xs) (S.crossing.incoming ⟨t.val,i⟩)) xs (L.first S t i)) ∧
    (∀ (t : S.Live) i, (J.last s hs).Answers B (shape m S.geom.right) x
      (record B q m b xs (S.crossing.outgoing ⟨t.val,i⟩)) xs (L.last S t i))
  | .idle _ => True

theorem enter (h : J.Fits) (B : Banks c) (s : Array.Slot) (hs : s ∈ Array.order c q)
    (xs : List Array.Slot) (a b : Frontier) (x : Bits d) (f : Tick m u v)
    (e : J.active L B s hs xs a b x f) :
    (J.guard L.empty h).Active B s hs xs a b x f := by
  cases f with
  | cell S =>
    refine ⟨fun t i => ?_,fun t i => ?_⟩
    · exact ((J.first s hs).checks _ _ _ _ _ _ L.empty
        (j := pin c s-1) (by have := in_range hs;omega) (h s hs).1).mpr (e.1 t i)
    · exact ((J.last s hs).checks _ _ _ _ _ _ L.empty
        (j := pin c s+1) (by omega) (h s hs).2).mpr (e.2 t i)
  | idle => exact trivial

def Answers : {xs : List Array.Slot} → {U V : ι → Frame} →
    Lines m U xs V → Frontier → Prop
  | [], _, _, _, _ => True
  | i::ys, _, _, A, a => ∀ e : i ∈ Array.order c q, ∀ f, Adjacent (2*c) (unmasked c i) a f →
    (∀ j, J.active L (banks (P j)) i e ys a f (z j) (A.head j)) ∧ Answers A.tail f

omit [Fintype ι] in
theorem check (h : J.Fits) {A : Lines m U xs V} {a : Frontier} (ok : J.Answers L z P A a) :
    (J.guard L.empty h).Checked z P A a := by
  induction xs generalizing U a with
  | nil => exact trivial
  | cons s xs ih =>
    intro hs f adj
    obtain ⟨now,later⟩ := ok hs f adj
    exact ⟨fun i => J.enter L h _ _ _ _ _ _ _ _ (now i),ih later⟩

def Valid := J.Answers L z P (paths P) (initial (2*c) q)

def compile (small : J.Small k) (space : k+3*(n+(vertexSize m+1)) ≤ w) (test : J.Valid L z P) :
    Grid ι c q D (Prefix.size m c d w+file m c q)
      (Board.price m n (Guard.budget m n k))
      ((J.guard L.empty (J.fits small space)).board.adapters.program D) :=
  (J.guard L.empty (J.fits small space)).grid z P (J.check L z P (J.fits small space) test)
    (J.small L (J.fits small space) small)

end Fourier.Staircase.Exchange.OpenRun.Padding.Arithmetic
