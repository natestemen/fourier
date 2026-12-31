import Fourier.StaircaseCauchyRates

/-!
# The complete parallel Clifford+T launch

This list includes the simultaneous rank exchanges, both Hadamard
layers, activation, marker erasure, the prefix sampler, and the signed
acceptance flag. The error is on the full tensor product, without a
clean-input restriction on the lane words.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis CliffordT.Boolean.Arithmetic Fmm.Shared
open Fmm.Square.Pulse (atLabel isometry)
namespace Machine
variable {a : Plan} {T : Type} {n m k q : ℕ} (M : Machine a T n m k)
    (w : Wires a n) (right : Bool) (K : Routine) (enough : m + scratch a ≤ q)
    (B : Table a n m)

def spread := Local.word (Hadamard.spread w.desc) M.E (room enough)
def erase := Local.word (w.pulse right) M.E (room enough)
def word := M.shift enough B ++
  ((M.spread w enough ++ ((M.arm w right enough ++ M.erase w right enough) ++
    M.process w right K enough)) ++ reverse (M.spread w enough))

theorem price : (M.word w right K enough B).length ≤ 4*10^11*(K.factor+1)*a.K*a.D^6 := by
  have e := Local.price (Hadamard.spread w.desc) M.E (room enough)
  rw [Hadamard.length] at e
  have f := Local.price (w.pulse right) M.E (room enough)
  have u : (w.pulse right).length ≤ 1 := by cases right <;> simp [Wires.pulse]
  have c := M.small.trans (LaunchCost.slots a)
  have d : g a ≤ 8*a.D := (Nat.lt_two_pow_self (n := g a)).le.trans (tags a)
  have p := M.arm_price w right enough
  have r := M.shift_price enough B
  simp only [word,List.length_append,reverse_length,spread,erase]
  apply (Nat.add_le_add r (Nat.add_le_add (Nat.add_le_add e
    (Nat.add_le_add (Nat.add_le_add p f) (M.process_price w right K enough))) e)).trans
  unfold scratch
  have q := grow a 0 6 (by decide)
  rw [pow_zero,mul_one] at q
  linarith only [Nat.mul_le_mul_left k u,c,Nat.mul_le_mul c d,q,
    grow a 1 6 (by decide),grow a 4 6 (by decide),
    Nat.zero_le (a.K*a.D^6),Nat.zero_le (K.factor*a.K*a.D^6)]

structure Mounted {I : Type} (pair : (I ⊕ I) ↪ Bits n) : Prop where
  records : ∃ pos, ∀ t z, Exchange.Stores pair B pos (M.E.encode (t,z))
  asks : ∀ t z i, B.tape.values (M.E.encode (t,z)) ∘ B.request (Catalog.request M.small i) = z i

variable [Fintype T] {I : Type} (R L : Dictionary (h a) a.d)
    (src : I ↪ Bits (a.d+1)) (rank : I ↪ Bits n) (tag : ∀ i, rank i w.run = false)

set_option maxHeartbeats 800000 in
theorem runs (res : Resident M.C M.E R L)
    (mount : M.Mounted B (w.pair right src rank tag)) :
    Runs (Particle.common M.E (room enough)) (Particle.common M.E (room enough))
      (M.word w right K enough B) (w.launch right R L src rank tag)
      (((a.d:ℝ)+2)*(k*Fmm.Gate.allowance a)) := by
  have h₁ : Runs (Particle.common M.E (room enough)) (Particle.common M.E (room enough))
      (M.arm w right enough) (atLabel (w.guard right R L)) 0 :=
    Arm.runs _ _ _ _ _ _ _ _ _ _ _ (w.free right) res.fixed (res.data right) (res.data (!right))
  have h₂ := Local.runs (w.pulse right) M.E (room enough)
  rw [w.pulse_matrix] at h₂
  have h₃ := w.pass_runs M.C M.E R L right K M.small
    ((M.prefix_space w right K).trans enough) ((M.flag_space w right K).trans enough)
    (room enough) res
  have core := (h₁.thenDo h₂ (w.guard_iso right R L)).thenDo h₃
    (Particle.product_iso (w.clean_iso right) (w.guard_iso right R L))
  have hs : Runs (Particle.common M.E (room enough)) (Particle.common M.E (room enough))
      (M.spread w enough) w.H 0 := Local.runs _ _ _
  have hs' := hs.back (mul_eq_one_comm.mp w.H_iso)
  have drive := (hs.thenDo core w.H_iso).thenDo hs' (Particle.product_iso
    (Particle.product_iso (w.processor_iso right R L)
      (Particle.product_iso (w.clean_iso right) (w.guard_iso right R L))) w.H_iso)
  obtain ⟨_,records⟩ := mount.records
  have ex := Exchange.runs (Catalog.request M.small) M.E
    ((Nat.add_le_add_left M.rank_space _).trans enough) (room enough) records mount.asks
  have final := ex.thenDo drive (Exchange.swap_iso _)
  simp only [zero_add,add_zero] at final
  exact final

end Machine
end Fourier.Staircase.Cauchy
