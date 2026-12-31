import Fourier.StaircaseSweepMeeting
import Fourier.StaircasePortListEngine

/-!
# The concrete resource bound for one compressed meeting

The word acts on a single shared bank. Its circuit assumptions have
been discharged down to Boolean programs on the endpoint and moving
cut labels, with their individual instruction counts. The local
synthesis routine is the only other implementation parameter.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT CliffordT.Synthesis Profile Peel Strip

variable {N p t b n j k : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}

abbrev capacity (N p t b j k : ℕ) :=
  Profile.width N p b j k (Port.Lists.count N p t b)

def step (N p b : ℕ) := (Nat.sqrt (2*b)+1)*(sizeBits N+p)^7
def rate (K : Routine) (j : ℕ) := 10^40*(K.factor+1)*(8*(j+11))^7

variable (K : Routine) (ht : t ≤ (N+1)^j) (T : Port.Lists.Format N p t b)

include ht in
theorem processor_price (small : b ≤ 2*N) :
    (Port.Lists.processor small K T).word.length ≤ rate K j * step N p b := by
  apply (Port.Lists.gates small K T).trans
  apply (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (allocation_root small ht) 7)).trans
  rw [rate,step]
  change 10^40*(K.factor+1)*(Nat.sqrt (2*b)+1)*_ ≤ _
  exact le_of_eq (by ring)

include K ht in
theorem space (small : b ≤ 2*N) (k : ℕ) :
    Site.fullSize b (capacity N p t b j k) ≤ k + (12+4*overheadRate)*b*(sizeBits N+p) +
      (10^32+10^23+33701)*Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5 := by
  have le : (allocation N p t b).D ≤ Public.scale j*(sizeBits N+p) :=
    (allocation_root small ht).trans (Nat.mul_le_mul_right _ (Nat.le_succ _))
  have bank : Port.Lists.count N p t b ≤
      10^32*Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5 := by
    apply (Port.Lists.qubits (allocation N p t b) (2*b) (depth N p t b) K).trans
    refine (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left le 5)).trans_eq ?_
    change 10^32*(Nat.sqrt (2*b)+1)*_ = _
    ring
  apply (Profile.shared small p j k (Port.Lists.count N p t b)).trans
  exact (Nat.add_le_add_right (Nat.add_le_add_right (Nat.add_le_add_right bank _) _) _).trans_eq
    (by ring)

variable (F : Programs W Y A d z fit large p t k)
    (J : Journey (widen (reserve N p b j k (Port.Lists.count N p t b))
      (Port.Lists.labels large K T)) (W.mixed Y A d))

theorem gates {u v h l : ℕ} (left : F.left.Counts u) (right : F.right.Counts v)
    (paid : J.Priced (h*step N p b) (l*step N p b)) :
    (meeting K ht F J).length ≤
      180*k+33*carrier N b + (W.meeting A d).letters*(lineRate K j u v*unit N p b) +
        (W.meeting A d).cells*((l+rate K j+2*h)*step N p b) := by
  apply (budget K ht F J left right paid (processor_price K ht T large)).trans
  exact le_of_eq (by ring)

end Fourier.Staircase.Sweep.Mobile
