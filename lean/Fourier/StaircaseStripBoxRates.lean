import Fourier.StaircaseStripBoxBridge
import Fourier.StaircaseStripSparse

/-!
# Resource bounds including the strip to box conversion

The corner table is shared. Its width is added once. Each reserved
letter costs at most twice the sampling allowance, including cleanup.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box.Bridge
open CliffordT CliffordT.Synthesis FiniteExterior

variable {a : Plan} {b r h l : ℕ} (z : ℕ) (f : Fin l ↪ Fin h)
    (le : sizeBits b ≤ a.d+1) (spare : r < a.K) (K : Routine)

private theorem depth (a : Plan) (n : ℕ) (pos : n ≠ 0) : a.d+1 ≤ (plan a).D^n :=
  ((Nat.le_succ _).trans (plan a).depth).trans (Nat.le_self_pow pos _)

theorem gates : (circuit z f le spare K).length ≤ l * (2*Step.cost a K) := by
  rw [circuit,List.length_append,two_mul,Nat.mul_add]
  refine Nat.add_le_add (Tape.gates _ _ _ _ _ _) ((Lane.gates _ _ _ _).trans ?_)
  apply Nat.mul_le_mul_left
  have u := depth a 6 (by decide)
  have t := Nat.mul_le_mul spare.le u
  have q := Nat.le_mul_of_pos_left ((plan a).D^6) a.positive
  unfold Step.cost
  have m := Nat.mul_le_mul_left (a.K*(plan a).D^6) (Nat.le_add_left 1 K.factor)
  linarith only [m,t,q,le,u,Nat.zero_le (r*a.d),Nat.zero_le r,Nat.zero_le ((plan a).D^6)]

include spare le in
theorem space (h : ℕ) :
    wires a z b r h ≤ z + h*(3*(a.d+1)) + 2*Step.workspace a := by
  apply (Tape.space _ _ _ spare.le _).trans
  have u := depth a 5 (by decide)
  have t := Nat.mul_le_mul spare.le u
  have q := Nat.le_mul_of_pos_left ((plan a).D^5) a.positive
  have m := Nat.mul_le_mul_left h le
  unfold extra Lane.extra Table.bits Lane.size cost Test.endAt Step.workspace
  linarith only [m,t,q,u,Nat.zero_le (r*a.d),Nat.zero_le r,Nat.zero_le a.d]

variable {N p t j m : ℕ}

theorem bits (small : b ≤ 2*N) : sizeBits b ≤ 2+sizeBits N+1 := by
  have h : Layout.ceilLog (b+1) ≤ 1+Layout.ceilLog (N+1) := by
    apply Layout.ceilLog_le_iff.mpr
    rw [pow_add]
    have := Layout.ceilLog_cover (N+1)
    omega
  unfold sizeBits
  omega

theorem sweep (small : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    (circuit (a := Sweep.allocation N p t b) z f (bits small) (Public.spare N p t b) K).length ≤
      l * (2*(Public.rate K j * (Sweep.allocation N p t b).K * (sizeBits N+p)^6)) :=
  (gates _ _ _ _ _).trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Public.letter K small ht)))

theorem exchange (small : m ≤ 2*N) (ht : t ≤ (N+1)^j) :
    (circuit (a := Sparse.allocate N p t b m) z f (bits small) (Sparse.spare N p t b m) K).length ≤
      l * (2*(Public.rate K j * (3*Primary.cutWidth b m+1) * (sizeBits N+p)^6)) := by
  refine (gates _ _ _ _ _).trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ ?_))
  unfold Step.cost Public.rate
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left _ Sparse.modes_cut)
    (Nat.pow_le_pow_left (Sparse.root (b := b) (p := p) small ht) 6)).trans
  exact le_of_eq (by ring)

end Fourier.Staircase.Peel.Box.Bridge
