import Fourier.StaircaseEndArithmetic

/-!
# Word size and instruction count for the two prefix sums

The estimates hold on every bit string. Heights and multiplicities
may each be as large as an arbitrary input word. No sortedness or
area promise is needed for this part of the proof.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Unsigned
open Sweep Cauchy.Cuts.Runs CliffordT CliffordT.Boolean

variable {a : FiniteExterior.Plan} {n b : ℕ} {s : Scope n}

def width (a : FiniteExterior.Plan) := 3*a.d+3

abbrev Source (a : FiniteExterior.Plan) (n : ℕ) := Fin (one a) → Fin n

def runs (u : Source a n) (x : Bits n) := Lookup.parse a (x ∘ u)

theorem fits (a : FiniteExterior.Plan) :
    (2:ℕ)^a.d + 2^a.d + 2^(2*a.d) + 2^(3*a.d) + 1 < 2^width a := by
  have h := Nat.pow_le_pow_right (by decide : 0 < 2) (show a.d ≤ 3*a.d by omega)
  have l := Nat.pow_le_pow_right (by decide : 0 < 2) (show 2*a.d ≤ 3*a.d by omega)
  have pos := Nat.two_pow_pos (3*a.d)
  rw [width,pow_add]
  omega

variable (u : Source a n) (z : Fin (a.K-1))

theorem first : Build (width a) s (fun x => (runs u x z).height) 0 :=
  Build.load (show a.d ≤ width a by unfold width;omega)
    (fun j => u (Fin.natAdd a.d (fields a (z,false,j))))

theorem second : Build (width a) s (fun x => (runs u x z).width) 0 :=
  Build.load (show a.d ≤ width a by unfold width;omega)
    (fun j => u (Fin.natAdd a.d (fields a (z,true,j))))

theorem first_bound (x : Bits n) : (runs u x z).height < 2^a.d := Compare.value_lt _
theorem second_bound (x : Bits n) : (runs u x z).width < 2^a.d := Compare.value_lt _

theorem product_bound (x : Bits n) (i : ℕ) :
    min i (runs u x z).height * (runs u x z).width ≤ 2^(2*a.d) := by
  rw [two_mul,pow_add]
  exact Nat.mul_le_mul ((min_le_right _ _).trans (first_bound u z x).le) (second_bound u z x).le

variable (length : a.K-1 ≤ 2^a.d)

include length in
theorem area_bound (x : Bits n) (i : ℕ) : Lookup.area (runs u x) i ≤ 2^(3*a.d) := by
  apply (Finset.sum_le_card_nsmul _ _ (2^(2*a.d)) (fun z _ => product_bound u z x i)).trans
  simp only [Finset.card_univ,Fintype.card_fin,smul_eq_mul]
  apply (Nat.mul_le_mul_right _ length).trans_eq
  rw [← pow_add,show a.d+2*a.d=3*a.d by omega]

include length in
theorem row_bound (x : Bits n) (i : ℕ) : Lookup.row (runs u x) i ≤ 2^(2*a.d) := by
  unfold Lookup.row
  apply (Finset.sum_le_card_nsmul _ _ (2^a.d) (fun z _ => ?_)).trans
  · simp only [Finset.card_univ,Fintype.card_fin,smul_eq_mul]
    apply (Nat.mul_le_mul_right _ length).trans_eq
    rw [← pow_add,two_mul]
  split
  · exact (second_bound u z x).le
  · exact Nat.zero_le _

variable {i : Scalar n} (address : Build (width a) s i 2)

include length address in
theorem area : Build (width a) s (fun x => Lookup.area (runs u x) (i x)) (6*a.K) := by
  have b₁ := Nat.two_pow_pos a.d
  have b₂ := Nat.two_pow_pos (2*a.d)
  have b₃ := Nat.two_pow_pos (3*a.d)
  have term (j : Fin (a.K-1)) : Build (width a) s
      (fun x => min (i x) (runs u x j).height * (runs u x j).width) 4 :=
    (address.lower (first u j)).mul (second u j)
      (fun x => (product_bound u j x _).trans_lt (by have h := fits a;omega))
  apply (Build.sum Finset.univ _ term
    (fun x => (area_bound u length x _).trans_lt (by have h := fits a;omega))).weaken
  simp only [Finset.card_univ,Fintype.card_fin]
  have := a.positive
  omega

include length address in
theorem row : Build (width a) s (fun x => Lookup.row (runs u x) (i x)) (6*a.K) := by
  have b₁ := Nat.two_pow_pos a.d
  have b₂ := Nat.two_pow_pos (2*a.d)
  have b₃ := Nat.two_pow_pos (3*a.d)
  have term (j : Fin (a.K-1)) : Build (width a) s
      (fun x => if i x < (runs u x j).height then (runs u x j).width else 0) 4 :=
    address.choose (first u j) (second u j) (Build.literal _ (Nat.two_pow_pos _))
  apply (Build.sum Finset.univ _ term
    (fun x => (row_bound u length x _).trans_lt (by have h := fits a;omega))).weaken
  simp only [Finset.card_univ,Fintype.card_fin]
  have := a.positive
  omega

end Fourier.Staircase.Profile.EdgeScan.Unsigned
