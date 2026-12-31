import Fourier.StaircaseExchangeGuardGrid
import Fourier.StaircaseExchangeRelabel

/-!
# Prices for the actual open program with coherent masking

The gate allowance for the processor and the active Boolean
arithmetic is supplemented by both selectors and the two moves.
All three words share the same register. The space bound retains
the endpoint, both row masks, both constants, and the entire file.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open Budget Primary CliffordT

variable {m b N p n d w k u v g c q t r : ℕ}

theorem vertex_bound (small : m ≤ 2*N) :
    vertexSize m ≤ ambient m*(4*(sizeBits N+p)) := by
  apply Nat.mul_le_mul_left
  have h := bits_le small
  omega

theorem ambient_pos (pos : 0 < m) : 0 < ambient m := by
  by_contra! h
  have e := area_le m
  rw [Nat.eq_zero_of_le_zero h,Nat.mul_zero] at e
  omega

theorem records_hold (big : M ≤ b) (wide : b ≤ m) :
    ambient m ≤ records b m ∧ steps b m ≤ records b m := by
  have pos := ambient_pos ((positive big).trans_le wide)
  have p1 : 1 ≤ steps b m := by
    have e : (1:ℝ) ≤ steps b m := (l_one big wide).trans (Nat.le_ceil _)
    exact_mod_cast e
  have e : steps b m * ambient m ≤ records b m := by unfold records;omega
  exact ⟨(Nat.le_mul_of_pos_left _ p1).trans e,(Nat.le_mul_of_pos_right _ pos).trans e⟩

def gateRate (g u v : ℕ) := g+30*u+182*(v+5)

theorem guard_cost (small : m ≤ 2*N) (pos : 0 < m)
    (active : k ≤ ambient m*(u*(sizeBits N+p)^7))
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5))
    (gates : t ≤ ambient m*(g*(sizeBits N+p)^7)) :
    t + Board.price m n (Guard.budget m n k) ≤
      ambient m*(gateRate g u v*(sizeBits N+p)^7) := by
  have depth : 0 < sizeBits N+p := by unfold sizeBits;omega
  have h : n ≤ ambient m*(v*(sizeBits N+p)^7) :=
    proc.trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right depth (by decide))))
  have y : vertexSize m ≤ ambient m*(4*(sizeBits N+p)^7) :=
    (vertex_bound small).trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
      (Nat.le_self_pow (by decide) _)))
  have one : 1 ≤ ambient m*(sizeBits N+p)^7 := Nat.mul_pos (ambient_pos pos) (Nat.pow_pos depth)
  rw [Guard.charge]
  apply (Nat.add_le_add gates (Nat.add_le_add (Nat.mul_le_mul_left _ active)
    (Nat.mul_le_mul_left _ (Nat.add_le_add (Nat.add_le_add h y) one)))).trans
  exact le_of_eq (by unfold gateRate;ring)

theorem guard_space (big : M ≤ b) (wide : b ≤ m) (small : m ≤ 2*N)
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5)) :
    Prefix.full m n (Exchange.slots b m) (steps b m) d w ≤
      d+w+records b m*((v+60)*(sizeBits N+p)^5) := by
  obtain ⟨a,f⟩ := records_hold big wide
  have size : sizeBits N+p ≤ (sizeBits N+p)^5 := Nat.le_self_pow (by decide) _
  have scale : records b m ≤ records b m*(sizeBits N+p)^5 :=
    Nat.le_mul_of_pos_right _ (by unfold sizeBits;positivity)
  have g : n ≤ records b m*(v*(sizeBits N+p)^5) :=
    proc.trans (Nat.mul_le_mul_right _ a)
  have h : 2*Exchange.slots b m ≤ 10*(records b m*(sizeBits N+p)^5) := by
    have := real_slots big wide
    omega
  have y : vertexSize m ≤ records b m*(4*(sizeBits N+p)^5) :=
    (vertex_bound small).trans (Nat.mul_le_mul a (Nat.mul_le_mul_left _ size))
  have z : 2 ≤ 2*(records b m*(sizeBits N+p)^5) := by
    have := ambient_pos ((positive big).trans_le wide);omega
  have j : file m (Exchange.slots b m) (steps b m) ≤ records b m*(44*(sizeBits N+p)^5) :=
    (file_bound big wide small).trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
      ((Nat.le_add_right _ _).trans size)))
  apply (Nat.add_le_add g (Nat.add_le_add (Nat.add_le_add h (Nat.add_le_add y
    (Nat.add_le_add_right z (d+w)))) j)).trans
  exact le_of_eq (by ring)

namespace Guard
variable {D : Processor m N p r n} {L : Alphabet D}
    (G : Guard m n c q d w L.empty)

theorem gates (small : m ≤ 2*N) (pos : 0 < m)
    (active : G.Small k) (cost : k ≤ ambient m*(u*(sizeBits N+p)^7))
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5))
    (gates : D.word.length ≤ ambient m*(g*(sizeBits N+p)^7)) :
    ∀ s ∈ Array.order c q,
      (G.board.adapters.program D s).length ≤ ambient m*(gateRate g u v*(sizeBits N+p)^7) := by
  intro s hs
  rw [Adapters.program,Hardware.cost,add_right_comm,add_comm]
  exact (Nat.add_le_add_left (G.board.gates (G.board_price active) s hs) _).trans
    (guard_cost small pos cost proc gates)

end Guard
end Fourier.Staircase.Exchange.OpenRun.Padding
