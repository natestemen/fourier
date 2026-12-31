import Fourier.StaircaseFourierSpectators
import Fourier.StaircaseBisectProgram

/-!
# Large exchange requests in the common resource table

Each virtual cut uses its physical crossing and sign circuits.
An exchange site can choose its own smaller charges, so long as all
of them are dominated by the same rates fixed at the root.
-/

noncomputable section
namespace Fourier.Staircase

structure Rates.Covers (T R : Rates) : Prop where
  gate : R.gates ≤ T.gates
  space : R.space ≤ T.space
  time : R.time ≤ T.time
  degree : R.degree ≤ T.degree
  slots : R.slotDegree ≤ T.slotDegree

variable {m p q w : ℕ} {T R : Rates} {P : Machine.Program} {req : Requests m q}
    {c : Call} {x y : Point m q}

theorem Expansion.raise (a : Expansion P R req p c x y w) (ok : T.Covers R) :
    Expansion P T req p c x y w := by
  obtain ⟨cs,g,t,s,j,r,peak,order,bill,eq,hj,hr,hp,body⟩ := a
  have hw : 0 ≤ c.work := by
    have h := c.Z_nonneg
    unfold Call.work
    cases c.kind <;> positivity
  have hl : 0 ≤ c.live := by unfold Call.live; cases c.kind <;> positivity
  have hd : (1:ℝ) ≤ ((sizeBits m+p:ℕ):ℝ) := by
    exact_mod_cast (show 1 ≤ sizeBits m+p by unfold sizeBits; omega)
  refine ⟨_,_,_,_,_,_,_,order,⟨?_,?_,?_⟩,eq,hj,hr,
    hp.trans (Nat.pow_le_pow_right (Nat.succ_pos _) ok.slots),body⟩
  · exact bill.gate.trans (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right ok.gate (by positivity)) hw)
  · exact bill.time.trans (mul_le_mul_of_nonneg_left (mul_le_mul ok.time
      (pow_le_pow_right₀ hd ok.degree) (by positivity) T.ht) hw)
  · exact bill.space.trans (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right ok.space (by positivity)) hl)

namespace Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Stream

inductive Request (P : Machine.Program) (T : Rates) (N p : ℕ) :
    {q : ℕ} → Requests N q → Call → Point N q → Point N q → ℕ → Prop where
  | rectangle {m u b x d g v e s keep k w : ℕ}
      {req : Requests N (workspace N p b m d u)}
      {A Z : Point N (workspace N p b m d u)}
      (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
      (ops : Ops N p ((N+1)^4) m u)
      (S : Stage (workspace N p b m d u)) (L : Job → Stage (workspace N p b m d u))
      (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) (cap : b ≤ N)
      (positive : 0 < g) (cost : Ordinary S L x g) (le : rate K u 4 ≤ g)
      (retained : keep ≤ d) (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6))
      (run : Region P req p ((N+1)^4) (v*(sizeBits N+p)^e) b m x S
        (cutsAt P req x (v*(sizeBits N+p)^e) K small pos ops L) A Z k w)
      (rates : T.Covers (localRates g (wireRate u s) ((g+16)*v) (7+e))) :
      Request P T N p req (call b m) A Z (workspace N p b m d u - keep + w)

theorem Request.expand (need : Request P T m p req c x y w) :
    Bisection.Remaining c ∧ Expansion P T req p c x y w := by
  cases need with
  | rectangle K small pos ops S L hx big wide dense cap positive cost le retained tag run rates =>
    exact ⟨.inr ⟨rfl,big,dense⟩,(child_expansion K small pos ops S L hx big wide dense cap positive
      cost le retained tag run).raise rates⟩

end Exchange.OpenRun.Padding.Active.Rect
end Fourier.Staircase
