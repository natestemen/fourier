import Fourier.StaircaseProfilePhase

/-!
# An unconditional signed permutation generator

The signed generator is the physical variable-size factorial bank
followed by at most one phase gate per slot and a single size phase.
Both costs and errors refer to the public width.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Rotation CliffordT.Synthesis CliffordT.Boolean.Compare
open Young Strip RectangleSchedule.Geometry

variable {m n s : ℕ} (a : Digit.Bank n (m+2) s) (K : Routine) (p : ℕ)

def positive : Pulse (n+Digit.scratch (m+2) p+1) where
  gates := a.circuit K p
  exactOp := a.ideal p
  err := s*tol p
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  close x := by
    rw [dist_eq_norm_sub]
    exact ContinuousLinearMap.le_of_opNorm_le _ (a.certified K p).error x

def signed (σ : Orientation) :=
  (positive a K p).thenDo (Pulse.literal (Parity.signWord a (Digit.scratch (m+2) p) σ))

def unitCost (K : Routine) (m p : ℕ) := (1011000+K.slotCoefficient)*(m+2+p+1)^6+2

theorem length (σ : Orientation) (hs : 0 < s) :
    (signed a K p σ).gates.length ≤ s * unitCost K m p := by
  rw [signed,Pulse.length_then,Pulse.gates_literal,unitCost,Nat.mul_add]
  exact Nat.add_le_add (a.certified K p).price ((Parity.stripe_length _ _ _).trans (by omega))

theorem err (σ : Orientation) : (signed a K p σ).err = s*tol p := by
  rw [signed,Pulse.err_then,Pulse.err_literal,add_zero]
  rfl

theorem apply (σ : Orientation) (x : Bits n) (hx : a.Zero x)
    (size : value (x ∘ a.sizeWord) = a.size x) :
    (signed a K p σ).exactOp (Digit.ket (Digit.scratch (m+2) p) x false) =
      ∑ g : GroupN (a.size x), (Shuffle.perm σ (a.size x)).amp g •
        Digit.ket (Digit.scratch (m+2) p) (a.encode x g) false := by
  rw [signed,Pulse.step,Pulse.literal_at]
  simp only [positive]
  rw [Digit.Bank.column _ _ _ _ hx,Digit.Bank.uniformState,map_sum]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [map_smul,Parity.signed _ _ _ size,smul_smul]
  change ((1/(Real.sqrt ((a.size x).factorial:ℝ):ℂ)) * (σ.character g:ℂ)) • _ =
    ((σ.character g:ℂ) / (Real.sqrt ((a.size x).factorial:ℝ):ℂ)) • _
  rw [one_div,div_eq_mul_inv,mul_comm]

theorem column (σ : Orientation) (x : Bits n) (hx : a.Zero x)
    {k : ℕ} (size : value (x ∘ a.sizeWord) = k) (le : k ≤ s) :
    let eq : a.size x = k := by rw [Digit.Bank.size,size,min_eq_right le]
    (signed a K p σ).exactOp (Digit.ket (Digit.scratch (m+2) p) x false) =
      ∑ g : GroupN k, (Shuffle.perm σ k).amp g •
        Digit.ket (Digit.scratch (m+2) p) (a.encodeAt x eq g) false := by
  intro eq
  cases eq
  exact apply _ _ _ _ _ hx size

end Fourier.Staircase.Profile.Factor
