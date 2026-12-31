import Fourier.StaircaseCauchyDynamic
import Fourier.StaircaseCauchySize

/-!
# End-to-end resources of the parallel star circuit

These deliberately loose constants include reloading the raw mass
circuit on every launch. The degree and number of occupied requests
do not appear in either bound.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck

variable {a : Plan} {q : ℕ} (K : Routine) (enough : width a + scratch (guarded a) ≤ q)

theorem joint_bound (right : Bool) : (joint K enough right).length ≤
    10^33*(K.factor+1)*a.K*a.D^6 := by
  have t := (Particle.Tagged.retained a).2
  rw [reverse_length] at t
  simp only [joint,List.length_append,reverse_length,readWord,Control.copy_length,
    place_length,install]
  rw [add_right_comm _ _ (size a + _),add_add_add_comm]
  apply (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (size_bound a) (size_bound a)) t)
    (worker_price K enough right)).trans
  linarith only [Nat.zero_le (K.factor*a.K*a.D^6),Nat.zero_le (a.K*a.D^6)]

theorem exact_length : (physical K enough).length =
    2*(Antisym.prepare a.height (Antisym.bits a)).length +
      ((2*a.rounds+1)*((joint K enough true).length+(joint K enough false).length) +
       a.rounds*(2^a.height+2^a.height)) := by
  rw [physical,List.length_append,List.length_append,reverse_length,
    Particle.Packet.length,transfer,place_length,Antisym.run,place_length]
  simp only [program,place_length,Particle.Tagged.test_length]
  omega

theorem gates : (physical K enough).length ≤ 10^36*(K.factor+1)*a.K*a.D^7 := by
  rw [exact_length]
  have rt : 2*a.rounds+1 ≤ 65*a.D := by
    have := a.rounds_bound
    have := a.size_pos
    omega
  have u := Nat.mul_le_mul rt (Nat.add_le_add
    (joint_bound K enough true) (joint_bound K enough false))
  have v : 2^a.height ≤ 2*a.K := a.overhead
  have w := Nat.mul_le_mul a.rounds_bound (Nat.add_le_add v v)
  linarith only [(Antisym.preparation a).1,u,w,grow a 1 7 (by decide),grow a 3 7 (by decide),
    Nat.zero_le (a.K*a.D^7),Nat.zero_le (K.factor*a.K*a.D^7)]

def word (a : Plan) (K : Routine) : Circuit (qubits a) :=
  physical K (q := working a) (a := a) le_rfl

theorem resource (a : Plan) (K : Routine) :
    qubits a ≤ 10^28*a.K*a.D^5 ∧
      (word a K).length ≤ 10^36*(K.factor+1)*a.K*a.D^7 :=
  ⟨qubit_bound a,gates K (q := working a) (a := a) le_rfl⟩

end Deck
end Fourier.Staircase.Cauchy
