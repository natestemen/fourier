import Fourier.StaircaseExchangeBankWires

/-!
# Removing all tests on masked sectors

Only two arithmetic programs for each active orientation remain.
The idle branches have no arithmetic assumptions. They are realized
within those same programs by the selector, two literal wires and
the indicated left or right neighbor.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry CliffordT

structure Guard (m n c q d w : ℕ) (blank : Bits n) where
  first : ∀ s, ∀ hs : s ∈ Array.order c q, Ports m n c q d w s hs blank (pin c s-1)
  last : ∀ s, ∀ hs : s ∈ Array.order c q, Ports m n c q d w s hs blank (pin c s+1)

namespace Guard
variable {m n c q d w N p r k : ℕ} {D : Processor m N p r n}
    {s : Array.Slot} {xs : List Array.Slot} {u v : Frame} {a b : Frontier}
    {L : Alphabet D} (G : Guard m n c q d w L.empty)

def board : Board m n (Prefix.size m c d w) c q :=
  ⟨fun i h => (G.first i h).load,fun i h => (G.last i h).load⟩

def Small (k : ℕ) := ∀ s, ∀ e : s ∈ Array.order c q, (G.first s e).cost + (G.last s e).cost ≤ k

def budget (m n k : ℕ) := k+6*(n+(vertexSize m+1))

theorem board_price (small : G.Small k) : G.board.Small (budget m n k) := by
  intro s e
  simp only [board,Ports.load_size,budget]
  have := small s e
  omega

def Active (B : Banks c) (s : Array.Slot) (hs : s ∈ Array.order c q)
    (xs : List Array.Slot) (a b : Frontier) (x : Bits d) : Tick m u v → Prop
  | .cell S =>
    (∀ (z : S.Live) i, (G.first s hs).Answers B (shape m S.geom.right) x
      (record B q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩)) xs (L.first S z i)) ∧
    (∀ (z : S.Live) i, (G.last s hs).Answers B (shape m S.geom.right) x
      (record B q m b xs (S.crossing.outgoing ⟨z.val,i⟩)) xs (L.last S z i))
  | .idle _ => True

theorem correct {B : Banks c} {x : Bits d} {f : Tick m u v} {hs : s ∈ Array.order c q}
    (suffix : s::xs <:+ Array.order c q) (y : Track B q m a (s::xs) u) (h : Here B s a b f)
    (active : G.Active B s hs xs a b x f) :
    G.board.Answers L B s hs xs a b (Prefix.pack B (shape m u.geom.right) x w) f := by
  cases f with
  | cell S =>
    have e : (actual B s).isSome = true := by rw [← h.label];rfl
    exact ⟨fun z i => (G.first s hs).on _ _ _ _ e (active.1 z i),
      fun z i => (G.last s hs).on _ _ _ _ e (active.2 z i)⟩
  | idle =>
    have e : actual B s = none := h.label.symm
    have valid := at_suffix hs suffix
    exact ⟨fun i => (G.first s hs).off _ _ _ _ e (left_fallback y h valid i),
      fun i => (G.last s hs).off _ _ _ _ e (right_fallback y h valid i)⟩

end Guard
end Fourier.Staircase.Exchange.OpenRun.Padding
