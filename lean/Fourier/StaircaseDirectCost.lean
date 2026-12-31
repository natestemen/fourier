import Fourier.StaircaseDirect

/-!
# Pricing the literal direct-exchange word

The tableau and enable bit are already live on entry. The exchange
reserves just the shared arithmetic tape and the order bit. No bound
on the number of labels in a straight shape is used.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Synthesis Layout

variable {m n p r N a x y : ℕ} (K : Routine) (c : Fin r) (h : a+(x+y) ≤ N)

theorem coordinate_width (cap : n ≤ 2*m) : sizeBits n ≤ sizeBits m + 1 := by
  have bound : ceilLog (n+1) ≤ ceilLog (m+1) + 1 := by
    rw [ceilLog_le_iff,pow_succ]
    have := ceilLog_cover (m+1)
    omega
  unfold sizeBits
  omega

def precision (m p : ℕ) := localBits m p ((m+1)^2)
def tapeSize (n m p : ℕ) := Pair.tape (sizeBits n) (precision m p) + 1
def gateFactor := (67000 + K.slotCoefficient)*16^5
def spaceFactor : ℕ := 2136*16^2

theorem prices (cap : n ≤ 2*m) :
    let D := sizeBits m + p
    (program n (precision m p) K (direct c a x y h)).length ≤ x*y*(gateFactor K*D^5) ∧
    tapeSize n m p ≤ spaceFactor*D^2 := by
  let D := sizeBits m + p
  have d : 2 ≤ D := by unfold D sizeBits; omega
  have w := coordinate_width cap
  have pr : sizeBits m + precision m p ≤ (2+11)*D := localBits_le le_rfl
  have small : sizeBits n + precision m p + 4 ≤ 16*D := by omega
  refine ⟨(length n _ K (direct c a x y h)).trans ?_,(Pair.scratch_bound _ _).trans ?_⟩
  · rw [direct_length,gateFactor,Nat.mul_assoc (67000 + _),← Nat.mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left small 5))
  · rw [spaceFactor,Nat.mul_assoc,← Nat.mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left small 2)

def exchangeCall (x y N : ℕ) : Call := ⟨.exchange,x+y,N⟩

theorem direct_scale (small : (x+y)^8 ≤ N^3) :
    ((x*y : ℕ) : ℝ) ≤ (exchangeCall x y N).work := by
  have cut := Call.direct (c := exchangeCall x y N) small
  have le : x*y ≤ (x+y)^2 := by
    rw [sq]
    exact Nat.mul_le_mul (by omega) (by omega)
  exact (Nat.cast_le.mpr le).trans (by rw [Nat.cast_pow]; exact cut.1)

def leafFactor (x y N : ℕ) : ℝ := if (x+y)^8 ≤ N^3 then 1 else M

theorem leaf_scale (hv : (exchangeCall x y N).Valid) (small : (x+y)^8 ≤ N^3 ∨ x+y < M) :
    ((x*y : ℕ) : ℝ) ≤ (exchangeCall x y N).work * leafFactor x y N := by
  unfold leafFactor
  split
  · rename_i cut
    rw [mul_one]
    exact direct_scale cut
  · rename_i large
    have le : x*y ≤ (x+y)*M := Nat.mul_le_mul (by omega) (by omega)
    apply (Nat.cast_le.mpr le).trans
    rw [Nat.cast_mul]
    exact mul_le_mul_of_nonneg_right
      (le_mul_of_one_le_right (Nat.cast_nonneg _) (Call.Z_one hv)) (Nat.cast_nonneg _)

theorem direct_cost {rates : Rates} {time : ℕ}
    (pos : 1 ≤ x+y) (small : (x+y)^8 ≤ N^3 ∨ x+y < M) (cap : n ≤ 2*m)
    (g : leafFactor x y N * (gateFactor K : ℝ) ≤ rates.gates) (s : (spaceFactor : ℝ) ≤ rates.space)
    (run : (time : ℝ) ≤ (exchangeCall x y N).work *
      (rates.time * ((sizeBits m + p : ℕ) : ℝ)^rates.degree)) :
    LocalCost rates m p (exchangeCall x y N)
      (program n (precision m p) K (direct c a x y h)).length time (tapeSize n m p) := by
  let D := sizeBits m + p
  have d : 1 ≤ (D : ℝ) := by exact_mod_cast (show 1 ≤ D by unfold D sizeBits; omega)
  have hv : (exchangeCall x y N).Valid := ⟨pos,by change x+y ≤ N; omega⟩
  have live : 1 ≤ (exchangeCall x y N).live :=
    one_le_pow₀ (Call.Z_one hv)
  obtain ⟨gate,space⟩ := prices (p := p) K c h cap
  refine ⟨(Nat.cast_le.mpr gate).trans ?_,run,(Nat.cast_le.mpr space).trans ?_⟩
  · rw [Nat.cast_mul,Nat.cast_mul (gateFactor K),Nat.cast_pow]
    have xy := leaf_scale hv small
    have np : 0 ≤ (D : ℝ)^5 := pow_nonneg (Nat.cast_nonneg D) _
    apply (mul_le_mul_of_nonneg_right xy (mul_nonneg (Nat.cast_nonneg (gateFactor K)) np)).trans
    rw [mul_assoc,← mul_assoc (leafFactor x y N)]
    have nw : 0 ≤ (exchangeCall x y N).work :=
      mul_nonneg (Nat.cast_nonneg _) (Call.Z_nonneg _)
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul g (pow_le_pow_right₀ d (by decide : 5 ≤ 7)) np rates.hg) nw
  · rw [Nat.cast_mul,Nat.cast_pow]
    exact (mul_le_mul s (pow_le_pow_right₀ d (by decide : 2 ≤ 6)) (by positivity) rates.hs).trans
      (le_mul_of_one_le_left (mul_nonneg rates.hs (by positivity)) live)

end Fourier.Staircase.Switch.Bank
