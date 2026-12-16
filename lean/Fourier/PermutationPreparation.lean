import Fourier.PermutationColumns

/-!
# End-to-end uniform permutation preparation

One gate word handles every size through the public capacity, with
an explicit binary layout, the same exact scratch cleanup forward and
backward, and operator error at most 2^(-p) in each direction. The
output is in factorial-rank encoding. No rank-to-array conversion is
charged or assumed.
-/

namespace Fourier.CliffordT.Digit
open Rotation Synthesis Equiv Layout

namespace Bank

variable {n m s : ℕ} (a : Bank n m s) (K : Routine) (p : ℕ)

/-- Precision for the whole bank, apportioned across its public slots. -/
def prepare := a.circuit K (precision s p)
noncomputable def exactPrepare := a.ideal (precision s p)

def bill (K : Routine) (m s p : ℕ) :=
  s*((1011000+K.slotCoefficient)*(m+precision s p+1)^6)

theorem prepare_certified :
    Block n (scratch m (precision s p)) (a.prepare K p) (a.exactPrepare p)
      (tol p) (bill K m s p) :=
  (a.certified K _).relax (allowance _ _) le_rfl

theorem prepare_slots :
    let gs := a.prepare K p
    let U := a.exactPrepare p
    Implements (fun _ => bill K m s p) (slot gs U) gs ∧ (slot gs U).tolerance ≤ tol p ∧
    Implements (fun _ => bill K m s p) (slot (reverse gs) U.symm) (reverse gs) ∧
    (slot (reverse gs) U.symm).tolerance ≤ tol p := by
  have h := a.prepare_certified K p
  exact ⟨slot_implements _ _ h.price,h.error,
    slot_implements _ _ (by rw [reverse_length]; exact h.price),h.inverse⟩

/-- The output for a group with exactly r letters, in the same
normalization as the subgroup extraction formula. -/
noncomputable def encodeAt (x : Bits n) {r : ℕ} (hr : a.size x = r)
    (g : Perm (Fin r)) : Bits n := a.encode x (hr.symm ▸ g)

theorem at_column (x : Bits n) (z : Bool) (hx : a.Zero x) {r : ℕ} (hr : a.size x = r) :
    a.exactPrepare p (ket (scratch m (precision s p)) x z) =
      ∑ g : Perm (Fin r), (((Real.sqrt (r.factorial:ℝ))⁻¹:ℝ):ℂ) •
        ket (scratch m (precision s p)) (a.encodeAt x hr g) z := by
  subst r
  rw [exactPrepare,column _ _ _ _ hx,uniformState]
  simp [encodeAt,normalization]

theorem near_column (x : Bits n) (z : Bool) (hx : a.Zero x) :
    ‖eval (a.prepare K p) (ket (scratch m (precision s p)) x z) -
      a.uniformState (precision s p) x z‖ ≤ tol p := by
  have e := ContinuousLinearMap.le_of_opNorm_le _ (a.prepare_certified K p).error
    (ket (scratch m (precision s p)) x z)
  rw [ket_norm,mul_one] at e
  rw [← a.column _ x z hx]
  exact e

theorem unprepare_near (x : Bits n) (z : Bool) (hx : a.Zero x) :
    ‖eval (reverse (a.prepare K p)) (a.uniformState (precision s p) x z) -
      ket (scratch m (precision s p)) x z‖ ≤ tol p := by
  have e := ContinuousLinearMap.le_of_opNorm_le _ (a.prepare_certified K p).inverse
    (a.uniformState (precision s p) x z)
  have hn : ‖a.uniformState (precision s p) x z‖ = 1 := by
    rw [← a.column _ x z hx,LinearIsometryEquiv.norm_map,ket_norm]
  rw [hn,mul_one] at e
  change ‖eval (reverse (a.prepare K p)) (a.uniformState (precision s p) x z) -
    (a.ideal (precision s p)).symm (a.uniformState (precision s p) x z)‖ ≤ tol p at e
  rw [a.unprepare _ x z hx] at e
  exact e

/-- On superpositions, the error depends only on the norm of the input,
not on the number of enabled sizes or permutations. -/
theorem coherent {ι : Type*} [Fintype ι] (x : ι → Bits n) (z : ι → Bool) (f : ι → ℂ)
    (hx : ∀ i, a.Zero (x i)) :
    let ψ := ∑ i, f i • ket (scratch m (precision s p)) (x i) (z i)
    ‖eval (a.prepare K p) ψ - ∑ i, f i • a.uniformState (precision s p) (x i) (z i)‖ ≤
      tol p * ‖ψ‖ := by
  intro ψ
  have he : a.exactPrepare p ψ = ∑ i, f i • a.uniformState (precision s p) (x i) (z i) := by
    rw [exactPrepare,show ψ = _ from rfl,map_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [map_smul,a.column _ _ _ (hx i)]
  rw [← he]
  exact ContinuousLinearMap.le_of_opNorm_le _ (a.prepare_certified K p).error ψ

end Bank

namespace Standard

def width (s : ℕ) := ceilLog (s+1)
def dataBits (s : ℕ) := width s + s*width s
def D (s p : ℕ) := 2*width s + p + 1

theorem fits (s : ℕ) : s < 2^width s := ceilLog_cover _

def bank (s : ℕ) : Bank (dataBits s) (width s) s where
  slots := ⟨fun t => Fin.natAdd (width s) (finProdFinEquiv t),
    fun _ _ e => finProdFinEquiv.injective ((Fin.natAdd_injective _ _) e)⟩
  sizeWord := fun i => i.castAdd (s*width s)
  apart := by
    intro i j h
    have e := congrArg Fin.val h
    change i.val = width s + (finProdFinEquiv j).val at e
    omega
  fits := (fits s).le

def input (s r : ℕ) : Bits (dataBits s) :=
  Fin.append (binary (width s) r) (fun _ : Fin (s*width s) => false)

theorem input_zero (s r : ℕ) : (bank s).Zero (input s r) :=
  fun _ => Fin.append_right _ _ _

theorem input_size (s r : ℕ) (hr : r ≤ s) : (bank s).size (input s r) = r := by
  have h : input s r ∘ (bank s).sizeWord = binary (width s) r :=
    funext fun i => Fin.append_left (binary (width s) r) (fun _ : Fin (s*width s) => false) i
  rw [Bank.size,h,binary_value _ _ (hr.trans_lt (fits s)),min_eq_right hr]

theorem D_bound (s p : ℕ) : width s + precision s p + 1 ≤ D s p := by
  have hl : ceilLog s ≤ width s := ceilLog_le_iff.mpr (fits s).le
  unfold D precision
  omega

def wires (s p : ℕ) := dataBits s + scratch (width s) (precision s p) + 1

theorem wire_bound (s p : ℕ) : wires s p ≤ (s+1)*width s + 33700*(D s p)^2 + 1 := by
  have h := (scratch_bound (width s) (precision s p)).trans
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (D_bound s p) 2))
  unfold wires dataBits
  rw [Nat.succ_mul]
  omega

def uniform (K : Routine) (s p : ℕ) : Circuit (wires s p) := (bank s).prepare K p

theorem gate_bound (K : Routine) (s p : ℕ) :
    (uniform K s p).length ≤ s * ((1011000+K.slotCoefficient)*(D s p)^6) :=
  ((bank s).prepare_certified K p).price.trans
    (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (D_bound _ _) _)))

/-- The standard allocation works for every r ≤ s, including 0 and s. -/
theorem column (s p r : ℕ) (hr : r ≤ s) :
    (bank s).exactPrepare p (ket (scratch (width s) (precision s p)) (input s r) false) =
      ∑ g : Perm (Fin r), (((Real.sqrt (r.factorial:ℝ))⁻¹:ℝ):ℂ) •
        ket (scratch (width s) (precision s p))
          ((bank s).encodeAt (input s r) (input_size s r hr) g) false :=
  (bank s).at_column p (input s r) false (input_zero _ _) (input_size s r hr)

end Standard
end Fourier.CliffordT.Digit
