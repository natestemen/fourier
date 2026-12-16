import Fourier.VirtualCut

/-!
# Local batch certificates imply correctness on every clean input

A batch consumes k live columns by their singleton reference semantics.
The incoming mask is part of its input. The chronological prefix is
shared by all mask branches and the whole list is shared by every size
and reference label. Different branches may use different intermediate
encodings. Only the ideal actions on basis states are tested here.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Hybrid

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
  {n k : ℕ} {ss ts : List (Step E)}

omit [NormedSpace ℂ E] in
private theorem append_valid {x : E} (h : Valid ss x) (t : Valid ts (spec ss x)) :
    Valid (ss ++ ts) x ∧ spec (ss ++ ts) x = spec ts (spec ss x) := by
  induction ss generalizing x with
  | nil => exact ⟨t,rfl⟩
  | cons s ss ih =>
    obtain ⟨v,e⟩ := ih h.2 t
    exact ⟨⟨h.1,v⟩,e⟩

/-- This local target contains only k applications of the crossing kernel. -/
def emit (out : Label (n+k) → E) (y : Space n k) : E :=
  ∑ t, suffix n k y t • out t

def point (a : Mask n k) (l : Label n) : Space n k := Pi.single a (Pi.single l 1)

private def suffixLinear (n k : ℕ) : Space n k ≃ₗ[ℂ] (Label (n+k) → ℂ) :=
  (front n k).symm.trans (fourier (n+k))

private theorem suffix_linear (y : Space n k) :
    suffix n k y = suffixLinear n k y := by
  obtain ⟨x,rfl⟩ := (front n k).surjective y
  rw [factorization]
  simp [suffixLinear]

/-- A single input permutation is a superposition over old labels
in exactly one mask sector. This is an identity of functions. -/
theorem front_single (a : Mask n k) (p : GroupN n) :
    front n k (Pi.single (pack n k (a,p)) 1) =
      ∑ l, fourier n (Pi.single p 1) l • point a l := by
  funext b l
  by_cases e : b = a
  · subst b
    have eq : (fun r => (Pi.single (pack n k (a,p)) 1 : GroupN (n+k) → ℂ) (pack n k (a,r))) =
        Pi.single p 1 := by
      funext r
      simp [Pi.single_apply]
    rw [front_apply, eq]
    simp [point, Finset.sum_apply, Pi.single_apply]
  · have eq : (fun r => (Pi.single (pack n k (a,p)) 1 : GroupN (n+k) → ℂ) (pack n k (b,r))) = 0 := by
      funext r
      simp [e]
    rw [front_apply, eq, map_zero]
    simp [point, Finset.sum_apply, e]

theorem assemble (a : Mask n k) (p : GroupN n) (out : Label (n+k) → E) :
    (∑ l, fourier n (Pi.single p 1) l • emit out (point a l)) =
      ∑ t, fourier (n+k) (Pi.single (pack n k (a,p)) 1) t • out t := by
  rw [← factorization, front_single]
  simp only [emit, suffix_linear, map_sum, map_smul, Finset.sum_apply, Pi.smul_apply,
    Finset.sum_smul, Finset.smul_sum, smul_smul, smul_eq_mul]
  rw [Finset.sum_comm]

/-- A local verification obligation for a batch with arbitrary clean
input and output encodings. Physical errors must hold coherently. -/
def Batch (mid : Mask n k → Label n → E) (out : Label (n+k) → E) (ts : List (Step E)) :=
  ∀ a l, Valid ts (mid a l) ∧ spec ts (mid a l) = emit out (point a l)

/-- All subproofs in a join refer to the identical prefix circuit,
even when masks are superposed. -/
inductive Slices : (d : ℕ) → (GroupN d → E) → (Label d → E) → List (Step E) → Prop where
  | empty {input : GroupN 0 → E} {out : Label 0 → E} {ss : List (Step E)}
      (base : Valid ss (input 1) ∧ ∀ l, spec ss (input 1) = out l) :
      Slices 0 input out ss
  | join {n k : ℕ} {input : GroupN (n+k) → E} {out : Label (n+k) → E}
      {mid : Mask n k → Label n → E} {ss ts : List (Step E)}
      (positive : 0 < k)
      (pre : ∀ a, Slices n (fun p => input (pack n k (a,p))) (mid a) ss)
      (batch : Batch mid out ts) :
      Slices (n+k) input out (ss ++ ts)

theorem Slices.correct {input : GroupN n → E} {out : Label n → E}
    (s : Slices n input out ss) (lin : ∀ t ∈ ss, LinearOnPromise t) (g : GroupN n) :
    Valid ss (input g) ∧ spec ss (input g) =
      ∑ l, fourier n (Pi.single g 1) l • out l := by
  induction s with
  | @empty input out ss base =>
    rw [Subsingleton.elim g 1]
    have card : Fintype.card (Label 0) = 1 := by
      rw [Fintype.card_sigma]
      simpa only [Fintype.card_prod, sq, Nat.factorial_zero] using Contents.dimension 0
    obtain ⟨l,hl⟩ := Fintype.card_eq_one_iff.mp card
    rw [Fintype.sum_eq_single l (fun j h => (h (hl j)).elim), ← Grid.grid_eq]
    simpa [Grid.grid] using And.intro base.1 (base.2 l)
  | @join n k input out mid ss ts pos pre batch ih =>
    obtain ⟨⟨a,p⟩,rfl⟩ := (pack n k).surjective g
    obtain ⟨v,e⟩ := ih a (fun t ht => lin t (List.mem_append_left _ ht)) p
    have hs := combine (ss := ts) (fun t ht => lin t (List.mem_append_right _ ht))
      (mid a) (fun l => (batch a l).1) (fourier n (Pi.single p 1))
    have ready : Valid ts (spec ss (input (pack n k (a,p)))) := by rw [e]; exact hs.1
    obtain ⟨vv,ee⟩ := append_valid v ready
    refine ⟨vv, ee.trans ?_⟩
    rw [e, hs.2]
    simp_rw [fun l => (batch a l).2]
    exact assemble a p out

variable {R : Type} [Fintype R]
    {input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] E}
    {output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] E}

/-- Sufficient basis tests on the clean cuts, with one common list of
physical steps across all coherent sectors. -/
def Sectors (ss : List (Step E)) (input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] E)
    (output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] E) : Prop :=
  ∀ (d : Fin (n+1)) (r : R), Slices d.val
    (fun g => input (EuclideanSpace.basisFun (Input n R) ℂ (⟨d,g⟩,r)))
    (fun l => output (EuclideanSpace.basisFun (Output n R) ℂ (⟨d,l⟩,r))) ss

theorem basis_of_slices (lin : ∀ t ∈ ss, LinearOnPromise t) (sectors : Sectors ss input output) :
    BasisProof ss input output (column (canonical n)) := by
  refine ⟨lin, ?_, ?_⟩
  · rintro ⟨⟨d,g⟩,r⟩
    exact ((sectors d r).correct lin g).1
  · rintro ⟨⟨d,g⟩,r⟩
    rw [column, map_sum]
    simp_rw [map_smul]
    exact ((sectors d r).correct lin g).2

theorem batched_of_slices {A B ε : ℝ} {price : Step E → ℕ}
    {groups : List (List (Step E))} {peak : ℕ}
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hε : 0 < ε)
    (bills : Billed n (bits ε) A B price [⟨.grid, n⟩] groups [] ss peak)
    (lin : ∀ t ∈ ss, LinearOnPromise t) (sectors : Sectors ss input output) :
    Guarantee n (bits ε) groups.length (gateConstant A) (spaceConstant B) price ss peak ε ∧
    (∀ x : EuclideanSpace ℂ (Input n R),
      dist (run ss (input x)) (output (unitary (canonical n) x)) ≤ ε/2 * ‖x‖) ∧
    (∀ y : EuclideanSpace ℂ (Output n R),
      dist ((run ss).symm (output y)) (input ((unitary (canonical n)).symm y)) ≤
        ε/2 * ‖y‖) :=
  canonical_batched_qft hA hB hε bills (basis_of_slices lin sectors)

end Fourier.Young.Cut
