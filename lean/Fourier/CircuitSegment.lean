import Fourier.CircuitImage

/-!
# Concatenating clean Clifford+T subroutines

Keep the chronological words and the proof steps aligned under
composition. Intermediate ideal images, including those inside a
recursive call, must agree on the full logical input space.
-/

noncomputable section
namespace Fourier.CliffordT
open Hybrid

variable {D : Type*} [NormedAddCommGroup D] [InnerProductSpace ℂ D]
    {q : ℕ} {L H K : D →ₗᵢ[ℂ] State q}

structure Segment (L H : D →ₗᵢ[ℂ] State q) where
  trace : List (Step (State q))
  words : List (Circuit q)
  contract : CorrectOn L H trace
  realizes : Realizes (fun _ => 1) trace words
  linear : ∀ t ∈ trace, LinearOnPromise t

def Slot.segment [CompleteSpace D] (a : Slot L H) : Segment L H :=
  ⟨a.trace,a.words,a.runs,a.realizes,a.linear⟩

namespace Segment

def skip (L : D →ₗᵢ[ℂ] State q) : Segment L L :=
  ⟨[],[],fun _ => ⟨trivial,rfl⟩,.nil,by simp⟩

def thenDo (a : Segment L H) (b : Segment H K) : Segment L K where
  trace := a.trace ++ b.trace
  words := a.words ++ b.words
  contract := a.contract.trans b.contract
  realizes := a.realizes.append b.realizes
  linear t ht := (List.mem_append.mp ht).elim (a.linear t) (b.linear t)

def emit (a : Segment L H) := a.words.flatten

theorem emit_join (a : Segment L H) (b : Segment H K) :
    (a.thenDo b).emit = a.emit ++ b.emit := by simp [emit,thenDo]

theorem emit_slot [CompleteSpace D] (a : Slot L H) : a.segment.emit = a.word := a.literal

variable (a : Segment L H)

/-- Reuse a physical subroutine on a smaller parameter space of ideal
inputs, without making copies of its gates or changing the ledger. -/
def restrict {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (j : E →ₗᵢ[ℂ] D) : Segment (L.comp j) (H.comp j) :=
  ⟨a.trace,a.words,fun x => a.contract (j x),a.realizes,a.linear⟩

def align {L' H' : D →ₗᵢ[ℂ] State q} (el : L = L') (eh : H = H') : Segment L' H' where
  trace := a.trace
  words := a.words
  contract := by rw [← el,← eh]; exact a.contract
  realizes := a.realizes
  linear := a.linear

theorem forward (x : D) :
    dist (eval a.emit (L x)) (H x) ≤ budget a.trace * ‖x‖ := by
  obtain ⟨ready,eq⟩ := a.contract x
  have h := Hybrid.forward ready
  rw [eq,L.norm_map,← a.realizes.eval_eq] at h
  exact h

theorem backward (x : D) :
    dist (eval (reverse a.emit) (H x)) (L x) ≤ budget a.trace * ‖x‖ := by
  obtain ⟨ready,eq⟩ := a.contract x
  have h := Hybrid.adjoint ready
  rw [eq,L.norm_map,← a.realizes.reverse_eq] at h
  exact h

theorem word_length : a.emit.length ≤ a.trace.length := by
  simpa [emit,cost] using a.realizes.price_le

theorem issued {n p calls peak : ℕ} {A B ε : ℝ}
    (bound : Guarantee n p calls A B (fun _ => 1) a.trace peak ε) :
    (a.emit.length : ℝ) ≤ 32 * (n : ℝ)^(3/2 : ℝ) * (A * logCost n p 7) ∧
    (reverse a.emit).length = a.emit.length ∧
    (peak : ℝ) ≤ 30 * n * (B * logCost n p 6) ∧
    ∀ x, dist (eval a.emit (L x)) (H x) ≤ ε/2 * ‖x‖ ∧
      dist (eval (reverse a.emit) (H x)) (L x) ≤ ε/2 * ‖x‖ := by
  obtain ⟨gates,rev,space,ok⟩ := a.realizes.guarantee bound
  refine ⟨gates,rev,space,fun x => ?_⟩
  obtain ⟨ready,eq⟩ := a.contract x
  have h := ok _ ready
  rw [eq,L.norm_map] at h
  exact h

end Segment
end Fourier.CliffordT
