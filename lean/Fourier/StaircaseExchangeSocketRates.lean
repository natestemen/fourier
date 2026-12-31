import Fourier.StaircaseExchangeSocketGrid

/-!
# Charging all workspace of the open arithmetic compiler

The reversible Boolean oracle stores one bit per Boolean instruction.
Consequently its straight-line jobs must fit the fifth-power space
budget, even though the processor running between the two relabelings
can use the larger seventh-power gate allowance.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open Budget Primary CliffordT

def jobLimit (m N p u : ℕ) := ambient m*(u*(sizeBits N+p)^5)
def scratchWidth (m n N p u : ℕ) := jobLimit m N p u + 3*(n+(vertexSize m+1))

variable {m N p n r b d g u v : ℕ}

theorem scratch_le (small : m ≤ 2*N) (pos : 0 < m)
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5)) :
    scratchWidth m n N p u ≤ ambient m*((u+3*(v+5))*(sizeBits N+p)^5) := by
  have vertex : vertexSize m ≤ ambient m*(4*(sizeBits N+p)^5) :=
    (vertex_bound small).trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
      (Nat.le_self_pow (by decide) _)))
  have base : 1 ≤ ambient m*(sizeBits N+p)^5 :=
    Nat.mul_pos (ambient_pos pos) (Nat.pow_pos (by unfold sizeBits;omega))
  unfold scratchWidth jobLimit
  apply (Nat.add_le_add_left (Nat.mul_le_mul_left 3
    (Nat.add_le_add proc (Nat.add_le_add vertex base))) _).trans
  exact le_of_eq (by ring)

def spaceRate (u v : ℕ) := u + 4*v + 75

theorem total_space (big : M ≤ b) (wide : b ≤ m) (small : m ≤ 2*N)
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5)) :
    Prefix.full m n (Exchange.slots b m) (steps b m) d (scratchWidth m n N p u) ≤
      d + records b m*(spaceRate u v*(sizeBits N+p)^5) := by
  have h : scratchWidth m n N p u ≤ records b m*((u+3*(v+5))*(sizeBits N+p)^5) :=
    (scratch_le small ((positive big).trans_le wide) proc).trans
      (Nat.mul_le_mul_right _ (records_hold big wide).1)
  apply (guard_space big wide small proc).trans
  apply (Nat.add_le_add_right (Nat.add_le_add_left h d) _).trans
  exact le_of_eq (by unfold spaceRate;ring)

namespace Arithmetic
variable {c q : ℕ} {D : Processor m N p r n} (L : Alphabet D)
    (J : Arithmetic m n c q d (scratchWidth m n N p u))
    (size : J.Small (jobLimit m N p u))

def built := J.guard L.empty (J.fits size le_rfl)

theorem total_gates (small : m ≤ 2*N) (pos : 0 < m)
    (proc : n ≤ ambient m*(v*(sizeBits N+p)^5))
    (gates : D.word.length ≤ ambient m*(g*(sizeBits N+p)^7)) :
    ∀ s ∈ Array.order c q,
      ((J.built L size).board.adapters.program D s).length ≤
        ambient m*(gateRate g u v*(sizeBits N+p)^7) := by
  apply Guard.gates _ small pos (J.small L (J.fits size le_rfl) size) _ proc gates
  exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
    (Nat.pow_le_pow_right (by unfold sizeBits;omega) (by decide)))

variable {ι : Type} [Fintype ι]

def grid (z : ι ↪ Bits d) (P : ι → Panel m c q) (test : J.Valid L z P) :
    Grid ι c q D (Prefix.size m c d (scratchWidth m n N p u)+file m c q)
      (Board.price m n (Guard.budget m n (jobLimit m N p u)))
      ((J.built L size).board.adapters.program D) :=
  J.compile L z P size le_rfl test

end Arithmetic
end Fourier.Staircase.Exchange.OpenRun.Padding
