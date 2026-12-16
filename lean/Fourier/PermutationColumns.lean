import Fourier.PermutationLabels

/-!
# The exact uniform permutation column and its reversal

The data input can include spectator bits in addition to the group-size
word. The coefficient refers to a real positive square root, fixing the
relative phases of all sizes, including the empty group.
-/

noncomputable section
namespace Fourier.CliffordT.Digit
open Rotation Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Equiv

variable {n k m s : ℕ}

private theorem product_clean {ι : Type*} (U : ι → Unitary (n+k+1))
    (h : ∀ i ψ, Clean n k ψ → Clean n k (U i ψ)) (is : List ι) (ψ : State (n+k+1))
    (hc : Clean n k ψ) : Clean n k (product U is ψ) := by
  induction is with
  | nil => exact hc
  | cons i is ih => exact h i _ ih

theorem Request.ideal_clean (q : Request n m) (p : ℕ) (ψ : State (n+scratch m p+1))
    (hc : Clean n (scratch m p) ψ) : Clean n (scratch m p) (q.exactDigit p ψ) := by
  refine product_clean (q.goal p) ?_ _ ψ hc
  intro i
  let u := tape (j := m+1) (q.leftTape i).program (Request.enable n m)
    (q.leftTape i).digits (q.denominator i) (bits m p)
  exact exchanged_clean (q.digit i) _ (Digit.ideal_clean u.program u.digits _ _)

def ket (k : ℕ) (x : Bits n) (z : Bool) : State (n+k+1) :=
  PiLp.single 2 (join (fresh k x) (fun _ => z)) 1

theorem ket_norm (k : ℕ) (x : Bits n) (z : Bool) : ‖ket k x z‖ = 1 := by
  rw [ket,PiLp.norm_single,norm_one]

theorem ket_clean (k : ℕ) (x : Bits n) (z : Bool) : Clean n k (ket k x z) := by
  rw [clean_iff]
  intro w i hi e
  rw [ket,PiLp.single_apply,if_neg]
  intro h
  rw [h,join_old] at e
  simp [fresh,hi.not_gt] at e

theorem ket_sample (k : ℕ) (x y : Bits n) (z u : Bool) :
    sample k (ket k x z) y u = if y = x ∧ u = z then 1 else 0 := by
  rw [sample,ket,PiLp.single_apply]
  have e : join (fresh k y) (fun _ => u) = join (fresh k x) (fun _ => z) ↔ y = x ∧ u = z := by
    constructor
    · intro h
      have t := congrArg Rotation.split h
      rw [split_join,split_join,Prod.mk.injEq] at t
      exact ⟨by simpa using congrArg (data (n := n) (k := k)) t.1,congrFun t.2 0⟩
    · rintro ⟨rfl,rfl⟩
      rfl
  simp only [e]

theorem sample_ext {ψ χ : State (n+k+1)} (hψ : Clean n k ψ) (hχ : Clean n k χ)
    (e : ∀ x : Bits n, ∀ z, sample k ψ x z = sample k χ x z) : ψ = χ := by
  apply pair_ext
  intro w
  by_cases h : fresh k (data w) = w
  · have es : ∀ b : Bits 1, pair (fresh k (data w)) ψ b = pair (fresh k (data w)) χ b := by
      intro b
      exact e (data w) (b 0)
    rw [h] at es
    exact PiLp.ext es
  · rw [hψ w h,hχ w h]

namespace Bank

variable (a : Bank n m s) (p : ℕ) (x : Bits n) (z : Bool)

theorem ideal_clean (ψ : State (n+scratch m p+1)) (hc : Clean n (scratch m p) ψ) :
    Clean n (scratch m p) (a.ideal p ψ) :=
  product_clean _ (fun i => (a.request i).ideal_clean p) _ ψ hc

open scoped Classical in
private def delta (u : Bool) (y : Bits n) : ℂ := if a.Outside y x ∧ u = z then 1 else 0

private theorem delta_independent (u : Bool) (i : Fin s) :
    (a.request i).Independent (a.delta x z u) := by
  classical
  intro y j
  have e : a.Outside (flip ((a.request i).digit j) y) x ↔ a.Outside y x := by
    have t (d : Fin n) (hd : ¬∃ l, a.slots l = d) : flip ((a.request i).digit j) y d = y d :=
      flip_other (fun he => hd ⟨(i,j),he.symm⟩) _
    exact ⟨fun h d hd => (t d hd).symm.trans (h d hd),fun h d hd => (t d hd).trans (h d hd)⟩
  simp only [delta,e]

private theorem delta_start (hx : a.Zero x) (u : Bool) (y : Bits n) :
    sample (scratch m p) (ket (scratch m p) x z) y u =
      if a.Zero y then a.delta x z u y else 0 := by
  classical
  rw [ket_sample]
  by_cases h : y = x
  · subst y
    simp [hx,delta,a.outside_refl x]
  rw [if_neg (by simp [h])]
  split
  · next hy =>
    have ne : ¬a.Outside y x := by
      intro e
      apply h
      funext j
      by_cases hj : ∃ l, a.slots l = j
      · obtain ⟨l,rfl⟩ := hj
        exact (hy l).trans (hx l).symm
      · exact e j hj
    simp [delta,ne]
  · rfl

/-- Equal-amplitude sum on the actual permutation labels in the physical
register, with every scratch bit zero. -/
def uniformState : State (n+scratch m p+1) :=
  ∑ g : Perm (Fin (a.size x)), normalization (a.size x) • ket (scratch m p) (a.encode x g) z

theorem uniform_clean : Clean n (scratch m p) (a.uniformState p x z) := by
  rw [clean_iff]
  intro w i hi e
  rw [uniformState,WithLp.ofLp_sum,Finset.sum_apply]
  apply Finset.sum_eq_zero
  intro g _
  have h := (clean_iff _ _ _).mp (ket_clean (scratch m p) (a.encode x g) z) w i hi e
  rw [PiLp.smul_apply,h,smul_zero]

private theorem uniform_sample (y : Bits n) (u : Bool) :
    sample (scratch m p) (a.uniformState p x z) y u =
      if a.Legal y then normalization (a.size y) * a.delta x z u y else 0 := by
  classical
  rw [sample,uniformState,WithLp.ofLp_sum,Finset.sum_apply]
  simp only [PiLp.smul_apply,smul_eq_mul]
  change (∑ g, normalization (a.size x) * sample (scratch m p) (ket (scratch m p)
    (a.encode x g) z) y u) = _
  by_cases h : a.Outside y x ∧ a.Legal y
  · obtain ⟨g,rfl⟩ := a.encode_surjective x y h.1 h.2
    rw [Finset.sum_eq_single g]
    · simp [ket_sample,delta,a.encode_legal,a.outside_encode,a.size_encode]
    · intro d _ hd
      simp [ket_sample,(a.encode_injective x).ne hd.symm]
    · simp
  · have ne (g) : y ≠ a.encode x g := by
      rintro rfl
      exact h ⟨a.outside_encode _ _,a.encode_legal _ _⟩
    have zr : (if a.Legal y then normalization (a.size y) * a.delta x z u y else 0) = 0 := by
      by_cases hl : a.Legal y
      · simp [hl,delta,show ¬a.Outside y x from fun h' => h ⟨h',hl⟩]
      · simp [hl]
    rw [zr]
    exact Finset.sum_eq_zero (fun g _ => by simp [ket_sample,ne g])

theorem column (hx : a.Zero x) : a.ideal p (ket (scratch m p) x z) = a.uniformState p x z := by
  apply sample_ext (a.ideal_clean _ _ (ket_clean _ _ _)) (a.uniform_clean p x z)
  intro y u
  rw [a.amplitudes p _ u _ (a.delta_independent x z u) (a.delta_start p x z hx u),uniform_sample]

theorem unprepare (hx : a.Zero x) :
    (a.ideal p).symm (a.uniformState p x z) = ket (scratch m p) x z := by
  rw [← a.column p x z hx,LinearIsometryEquiv.symm_apply_apply]

end Bank
end Fourier.CliffordT.Digit
