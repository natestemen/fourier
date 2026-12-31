import Fourier.StaircaseCauchyUniformWord

/-!
# Width of the programmable circuit

Include the entire classical record, a second copy for calculation,
every Boolean workspace bit of the FMM and rank tables, the physical
antisymmetric transfer, and the maximum live synthesis workspace.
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
variable (a : Plan)

def working := width a + scratch (guarded a)
def qubits := working a + size a

theorem rank_bound : rankBits a ≤ 50000*a.K*a.D := by
  have h := Nat.mul_le_mul (LaunchCost.slots (guarded a)) (word_bound a)
  have u := Particle.Tagged.guarded_cost a 1
  have e : 1 ≤ a.K*a.D := Nat.mul_le_mul a.positive a.size_pos
  unfold rankBits slots height
  linarith only [h,u,e]

theorem data_bound : data a ≤ 20000*a.K*a.D^3 := by
  have e := (Antisym.slots a.round (show 2^a.height ≤ a.round.K from le_rfl)).2
  change data a ≤ _ at e
  rw [mul_assoc] at e
  exact e.trans ((Nat.mul_le_mul_left 1100 (a.cost_round 3)).trans (by
    rw [← mul_assoc,← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide))))

theorem qubit_bound : qubits a ≤ 10^28*a.K*a.D^5 := by
  have e := (Particle.Tagged.retained a).1
  change massBits a + scratch (guarded a) ≤ _ at e
  unfold qubits working width size
  linarith only [e,data_bound a,rank_bound a,grow a 1 5 (by decide),grow a 3 5 (by decide),
    Nat.zero_le (scratch (guarded a)),Nat.zero_le (a.K*a.D^5)]

theorem size_bound : size a ≤ 10^28*a.K*a.D^6 :=
  le_trans (Nat.le_add_left _ (working a)) ((qubit_bound a).trans (by
    linarith only [grow a 5 6 (by decide)]))

variable {a} {q : ℕ} (K : Routine) (enough : width a + scratch (guarded a) ≤ q)

theorem worker_price (right : Bool) : (worker K enough right).length ≤
    (8*10^11*16^6)*(K.factor+1)*a.K*a.D^6 := by
  have e := (machine a (fun _ => false)).price
    (Address.wires a) right K enough (table a right)
  have t := Nat.mul_le_mul_left (4*10^11*(K.factor+1)) (Particle.Tagged.guarded_cost a 6)
  unfold worker
  linarith only [e,t]

end Deck
end Fourier.Staircase.Cauchy
