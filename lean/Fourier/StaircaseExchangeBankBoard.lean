import Fourier.StaircaseExchangeBankTouch
import Fourier.StaircaseExchangeBankEngine

/-!
# Building a complete grid directly from Boolean jobs

The programs are supplied once per public slot. The remaining local
equalities are classical answers and zero-workspace conditions on
specific legal labels. Errors, phases, cleanup, coherent masking and
prices of all other parts are derived here.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry CliffordT

structure Board (m n t c q : ℕ) where
  first : ∀ s, ∀ h : s ∈ Array.order c q, Load m n t c q (index s h)
  last : ∀ s, ∀ h : s ∈ Array.order c q, Load m n t c q (index s h)

namespace Board
variable {ι : Type} [Fintype ι] {U V : ι → Frame}
    {c m q n t N p r k : ℕ} {D : Processor m N p r n} {a b : Frontier}
    {B : ι → Banks c} {s : Array.Slot} {xs : List Array.Slot} {u v : Frame}
    (M : Board m n t c q) (L : Alphabet D) (h : ι ↪ Bits t)

def adapters : Adapters m n t c q where
  first s := if e : s ∈ Array.order c q then (M.first s e).program else []
  last s := if e : s ∈ Array.order c q then (M.last s e).program else []

def Small (k : ℕ) := ∀ s, ∀ e : s ∈ Array.order c q, (M.first s e).size+(M.last s e).size ≤ k

def price (m n k : ℕ) := 30*k+2*(n+(vertexSize m+1))

theorem gates (small : M.Small k) (s : Array.Slot) (e : s ∈ Array.order c q) :
    (M.adapters.first s).length+(M.adapters.last s).length ≤ price m n k := by
  simp only [adapters,dif_pos e,price]
  have := (M.first s e).cost
  have := (M.last s e).cost
  have := small _ e
  omega

def Answers (H : Banks c) (s : Array.Slot) (e : s ∈ Array.order c q)
    (xs : List Array.Slot) (a b : Frontier) (w : Bits t) :
    Tick m u v → Prop
  | .cell S =>
    (∀ (z : S.Live) i, (M.first s e).Computes s xs w
      (record H q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩)) (L.first S z i)) ∧
    (∀ (z : S.Live) i, (M.last s e).Computes s xs w
      (record H q m b xs (S.crossing.outgoing ⟨z.val,i⟩)) (L.last S z i))
  | .idle d =>
    (∀ i : d.Key, (M.first s e).Computes s xs w (record H q m a (s::xs) i) L.empty) ∧
    (∀ i : d.Key, (M.last s e).Computes s xs w (record H q m b xs i) L.empty)

theorem one {H : Banks c} {w : Bits t} {f : Tick m u v} {e : s ∈ Array.order c q}
    (suffix : s::xs <:+ Array.order c q) (ok : M.Answers L H s e xs a b w f) :
    read L H q s xs a b w (M.adapters.first s) (M.adapters.last s) f := by
  simp only [adapters,dif_pos e]
  have matchSlot := at_suffix e suffix
  cases f with
  | cell S => exact ⟨fun z i => (M.first s e).apply matchSlot (ok.1 z i),
      fun z i => (M.last s e).apply matchSlot (ok.2 z i)⟩
  | idle => exact ⟨fun i => (M.first s e).apply matchSlot (ok.1 i),
      fun i => (M.last s e).apply matchSlot (ok.2 i)⟩

def Correct (B : ι → Banks c) : {xs : List Array.Slot} → {U V : ι → Frame} →
    Lines m U xs V → Frontier → Prop
  | [], _, _, _, _ => True
  | s::ys, _, _, A, a => ∀ e : s ∈ Array.order c q, ∀ f, Adjacent (2*c) (unmasked c s) a f →
    (∀ i, M.Answers L (B i) s e ys a f (h i) (A.head i)) ∧ Correct B A.tail f

omit [Fintype ι] in
theorem tests {A : Lines m U xs V} (ok : M.Correct L h B A a)
    (suffix : xs <:+ Array.order c q) : Tests B L h M.adapters A a := by
  induction xs generalizing U a with
  | nil => exact trivial
  | cons s xs ih =>
    have e : s ∈ Array.order c q := suffix.subset List.mem_cons_self
    rw [Tests]
    intro f adj
    rw [Correct] at ok
    obtain ⟨now,next⟩ := ok e f adj
    exact ⟨fun i => M.one L suffix (now i),ih next (List.IsSuffix.trans
      (List.suffix_cons _ _) suffix)⟩

def compile (P : ι → Panel m c q) (ok : M.Correct L h (header P) (paths P) (initial (2*c) q))
    (small : M.Small k) : Grid ι c q D (t+file m c q) (price m n k) (M.adapters.program D) :=
  grid L h M.adapters P (M.tests L h ok (List.suffix_refl _)) (M.gates small)

end Board
end Fourier.Staircase.Exchange.OpenRun.Padding
