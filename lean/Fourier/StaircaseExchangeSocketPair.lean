import Fourier.StaircaseExchangeSocketNeighbor
import Fourier.StaircaseExchangeGuardBounds

/-!
# A crossing from two classical computations

Only the forward and inverse Boolean jobs must be provided.
Scratch is bounded by their sizes plus the fixed branch selectors.
The input addressing, gate controls, output field and execution
order follow from the public crossing address.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open CliffordT Prefix

structure JobPair (m n c q d w : ℕ) (s : Array.Slot) (hs : s ∈ Array.order c q) where
  forward : Boolean.Job (Mux.inputs (firstTarget m n c q d w)).card n
  inverse : Boolean.Job (Mux.inputs (lastTarget m n c q d w s hs)).card (vertexSize m+1)

namespace JobPair

variable {m n c q d w : ℕ} {s : Array.Slot} {hs : s ∈ Array.order c q}
    (J : JobPair m n c q d w s hs)

def cost := J.forward.size+J.inverse.size

def Fits := J.forward.size + 3*n ≤ w ∧ J.inverse.size + 3*(vertexSize m+1) ≤ w

def ports (blank : Bits n) {j : ℕ} (ne : j ≠ pin c s) (h : J.Fits) :
    Ports m n c q d w s hs blank j where
  forward := (frontLayout m n c q d w s hs blank).build J.forward h.1
  backward := (backLayout hs ne).build J.inverse h.2
  send := (frontLayout m n c q d w s hs blank).wired J.forward h.1
  read := (backLayout hs ne).wired J.inverse h.2

variable (B : Banks c) (e : Bits (vertexSize m)) (x : Bits d) (v : Bits (file m c q))
    (xs : List Array.Slot) (y : Bits n)

def Answers : Prop :=
  J.forward.program.answer J.forward.output
    (Prefix.raw B e x (fun _ : Fin n => false) v w ∘ Mux.readWire (firstTarget m n c q d w)) = y ∧
  J.inverse.program.answer J.inverse.output
    (Prefix.raw B e x y (clear s xs v) w ∘ Mux.readWire (lastTarget m n c q d w s hs)) =
      v ∘ (index s hs).chosen m

theorem checks (blank : Bits n) {j : ℕ} (ne : j ≠ pin c s) (h : J.Fits) :
    (J.ports blank ne h).Answers B e x v xs y ↔ J.Answers B e x v xs y := by
  unfold Ports.Answers Answers
  simp only [ports,Mux.Layout.arithmetic]

theorem price (blank : Bits n) {j : ℕ} (ne : j ≠ pin c s) (h : J.Fits) :
    (J.ports blank ne h).cost = J.cost := rfl

end JobPair

structure Arithmetic (m n c q d w : ℕ) where
  first : ∀ s, ∀ hs : s ∈ Array.order c q, JobPair m n c q d w s hs
  last : ∀ s, ∀ hs : s ∈ Array.order c q, JobPair m n c q d w s hs

namespace Arithmetic
variable {m n c q d w k : ℕ} (J : Arithmetic m n c q d w)

def Small (k : ℕ) := ∀ s, ∀ e : s ∈ Array.order c q, (J.first s e).cost+(J.last s e).cost ≤ k

def Fits := ∀ s, ∀ e : s ∈ Array.order c q, (J.first s e).Fits ∧ (J.last s e).Fits

theorem fits (small : J.Small k) (space : k+3*(n+(vertexSize m+1)) ≤ w) : J.Fits := by
  intro s hs
  have := small s hs
  unfold JobPair.cost at this
  unfold JobPair.Fits
  omega

def guard (blank : Bits n) (h : J.Fits) : Guard m n c q d w blank where
  first s hs := (J.first s hs).ports blank (by have := in_range hs;omega) (h s hs).1
  last s hs := (J.last s hs).ports blank (by omega) (h s hs).2

theorem small {N p r : ℕ} {D : Processor m N p r n} (L : Alphabet D)
    (h : J.Fits) (e : J.Small k) : (J.guard L.empty h).Small k := e

end Arithmetic
end Fourier.Staircase.Exchange.OpenRun.Padding
