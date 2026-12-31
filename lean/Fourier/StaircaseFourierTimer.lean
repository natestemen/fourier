import Fourier.StaircaseFourierSpace

/-!
# Charging the public timer directly

The number of leaves also counts every padded operation in the last
group. It is bounded from the public sizes alone, so the proof does
not need a distinguished occupied file.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}
variable {s D C h : ℕ}

def Bounded (U : Instruction r w) (L : ℕ) : {h t : ℕ} → Tree n m r D C k h t → Prop
  | _,_,.leaf _ a => (U k a).length ≤ L
  | _,_,.split _ _ l q => Bounded U L l ∧ Bounded U L q

variable {L : ℕ} {U : Instruction r w}

theorem tree_bound {T : Tree n m r D C k h t} (price : Bounded U L T)
    (cap : k ≤ m) (room : 2^h*k ≤ t) (small : t ≤ s) :
    (runTree U cap T room small).length ≤ T.routing + 2^h*L := by
  induction T with
  | @leaf t N label =>
    rw [runTree,wrap,List.length_append,List.length_append,reverse_length,extend,
      place_length,place_length,Tree.routing,← N.size small,pow_zero,one_mul]
    change (U k label).length ≤ L at price
    omega
  | @split h t N A l q ihl ihr =>
    have next : 2^h*k ≤ 2^(h+1)*k :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))
    rw [Bounded] at price
    specialize ihl price.1 next (room.trans small)
    specialize ihr price.2 next (room.trans small)
    rw [runTree,wrap,wrap]
    simp only [List.length_append,reverse_length,extend,place_length,Boolean.onFront_size,
      Tree.routing]
    rw [← N.size small,show 2^(h+1)*L = 2^h*L*2 by ring]
    omega

theorem list_bound (cap : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (ts : List (Batch n m r D C s k)) (price : ∀ T ∈ ts, Bounded U L T) :
    (emit U cap hk hs ts).length ≤ routing ts + ts.length * span s k * L := by
  induction ts with
  | nil => exact Nat.zero_le _
  | cons T ts ih =>
    specialize ih (fun W h => price W (List.mem_cons_of_mem _ h))
    have first := tree_bound (price T List.mem_cons_self) cap (span_bounds hk hs).1 le_rfl
    rw [emit,List.flatMap_cons,List.length_append]
    apply (Nat.add_le_add first ih).trans_eq
    simp only [routing,List.map_cons,List.sum_cons,List.length_cons,span]
    ring

namespace Schedule
variable {e : ℕ} (S : Schedule n m r w D C s k e)

def Priced (L : ℕ) := ∀ T ∈ S.ts, Bounded S.instructions L T

theorem price (p : S.Priced L) :
    S.program.length ≤ (e+s)*L + 2*(s+e*k)*((180*C+50000)*D^5) := by
  have seq := account S.ts
  rw [S.count] at seq
  have h := (Sequence.resources (A := 180*C+50000) (B := C+248)
    S.nonempty S.fits S.depth seq).1
  have l : span s k ≤ s := (Nat.le_mul_of_pos_right _ S.nonempty).trans
    (span_bounds S.nonempty S.fits).1
  apply (list_bound S.cap S.nonempty S.fits S.ts p).trans
  rw [S.count,Nat.add_comm (routing S.ts)]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ ((group_cover s k e).2.le.trans
    (Nat.add_le_add_left l e))) h

end Schedule
end Fourier.Staircase.Routing.Resident

namespace Fourier.Staircase.Transform
variable {m p b n a r w D C u k e H J L G : ℕ}

def timerRate (H G C J : ℕ) := 2*H*G + moveFactor H C J

theorem public_price {active : ℕ} (h : PlanLimits b m p active a r w D u k e H J L)
    (S : Routing.Resident.Schedule n a r w D C u k e)
    (price : S.Priced (G*Sweep.Mobile.step m p b)) :
    S.program.length ≤ timerRate H G C J * volume m p b := by
  apply (S.price price).trans
  rw [timerRate,add_mul _ (moveFactor H C J)]
  refine Nat.add_le_add ?_ (movement h.bank h.events h.request h.size C)
  apply (Nat.mul_le_mul_right _ (Nat.add_le_add h.events h.bank)).trans_eq
  unfold volume
  ring

end Fourier.Staircase.Transform
