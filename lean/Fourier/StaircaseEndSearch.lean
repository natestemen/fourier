import Fourier.StaircaseEndSum

/-!
# Sharing the current row in the binary search

The probe at each depth is built from one saved word. Both arms of
the conditional and both weighted sums are charged, regardless of
which branch acts on a particular basis state.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Unsigned
open Cauchy.Cuts.Runs CliffordT

variable {a : FiniteExterior.Plan} {n z : ℕ} {s : Scope n}
    (lo hi : Source a n) (length : a.K-1 ≤ 2^a.d) (cap : z < 2^a.d+2^a.d)

def delta (i : Scalar n) : Scalar n :=
  fun x => Lookup.area (runs hi x) (i x) - Lookup.area (runs lo x) (i x)

def search (z d : ℕ) (j : Scalar n) : Scalar n :=
  fun x => Lookup.locate (fun u =>
    z < Lookup.area (runs hi x) u - Lookup.area (runs lo x) u) d (j x)

include length in
theorem difference {i : Scalar n} (u : Build (width a) s i 2) :
    Build (width a) s (delta lo hi i) (12*a.K+1) :=
  ((area hi length u).sub (area lo length u)).weaken (by omega)

theorem word_space (a : FiniteExterior.Plan) : 2^a.d + 2^a.d + 1 < 2^width a := by
  have p := Nat.two_pow_pos (2*a.d)
  have q := Nat.two_pow_pos (3*a.d)
  have h := fits a
  omega

theorem search_next (d : ℕ) (j : Scalar n) :
    search lo hi z (d+1) j = search lo hi z d
      (fun x => if z < delta lo hi (fun x => j x+2^d) x then j x else j x+2^d) := by
  funext x
  rw [search,Lookup.locate,search,delta]
  split <;> rfl

theorem search_bound (d : ℕ) (j : Scalar n) (x : Bits n) :
    search lo hi z d j x < j x + 2^d := by
  induction d generalizing j with
  | zero => simp [search,Lookup.locate]
  | succ d ih =>
    let mid := fun x => j x + 2^d
    let v : Scalar n := fun x => if z < delta lo hi mid x then j x else mid x
    have h := ih v
    have small : v x ≤ j x + 2^d := by
      simp only [v,mid];split
      · exact Nat.le_add_right _ _
      · exact le_rfl
    rw [search_next]
    change search lo hi z d v x < _
    rw [pow_succ]
    omega

include length cap in
theorem search_word (d : ℕ) {j : Scalar n}
    (cached : j ∈ s) (budget : ∀ x, j x + 2^d ≤ 2^a.d) :
    Build (width a) s (search lo hi z d j) (d*(20*a.K)) := by
  induction d generalizing s j with
  | zero =>
    rw [zero_mul]
    exact Build.saved cached
  | succ d ih =>
    let mid := fun x => j x + 2^d
    let v : Scalar n := fun x => if z < delta lo hi mid x then j x else mid x
    have gap := word_space a
    have p : 2^d < 2^width a := by
      have t := budget (blank n)
      rw [pow_succ] at t
      omega
    have m : Build (width a) s mid 2 :=
      (Build.saved cached).add (Build.literal _ p) (by
        intro x
        have t := budget x
        rw [pow_succ] at t
        omega)
    have step : Build (width a) s v (20*a.K) :=
      (Build.choose (Build.literal z (by omega)) (difference lo hi length m)
        (Build.saved cached) m).weaken (by have := a.positive;omega)
    have next (x) : v x + 2^d ≤ 2^a.d := by
      have h := budget x
      rw [pow_succ] at h
      simp only [v,mid]
      split <;> omega
    have tail := ih (s := insert v s) (j := v) (Set.mem_insert _ _) next
    rw [search_next]
    change Build (width a) s (search lo hi z d v) _
    exact (step.bind tail).weaken (by rw [Nat.succ_mul d];omega)

abbrev position (z : ℕ) := search lo hi z a.d (fun _ => 0)

include length cap in
theorem position_word : Build (width a) s (position lo hi z) (1+a.d*(20*a.K)) :=
  Build.bind (Build.literal 0 (Nat.two_pow_pos _))
    (search_word lo hi length cap a.d (Set.mem_insert _ _) (by simp))

theorem position_bound (x : Bits n) : position lo hi z x < 2^a.d := by
  simpa only [zero_add] using search_bound (z := z) lo hi a.d (fun _ => 0) x

end Fourier.Staircase.Profile.EdgeScan.Unsigned
