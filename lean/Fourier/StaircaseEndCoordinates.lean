import Fourier.StaircaseEndSearch

/-!
# Computing both coordinates and the zero padding

Both outputs include the complete rank search in their instruction
counts. The bounded literals and intermediate values also cover a
query beyond the end of a valid strip.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Unsigned
open RectangleSchedule CliffordT

variable {a : FiniteExterior.Plan} {n b z : ℕ} {s : Scope n}
    (lo hi : Source a n) (length : a.K-1 ≤ 2^a.d)
    (small : b < 2^a.d) (cap : z < 2^a.d+2^a.d)

def result (b z : ℕ) (x : Bits n) : Cell := Lookup.slot (runs lo x) (runs hi x) b z

def count (a : FiniteExterior.Plan) := 80*a.K*(a.d+1)

include length small in
theorem bound_word :
    Build (width a) s (delta lo hi (fun _ => b)) (12*a.K+1) :=
  difference lo hi length ((Build.literal b (by have := word_space a;omega)).weaken (by decide))

include length small cap in
theorem horizontal : Build (width a) s (fun x => (result lo hi b z x).1) (count a) := by
  let j := position lo hi z
  have pos := Nat.two_pow_pos a.d
  have space := word_space a
  have eq : (fun x => (result lo hi b z x).1) =
      fun x => if z < delta lo hi (fun _ => b) x then j x+1 else 0 := by
    funext x
    simp only [result,Lookup.slot,j,delta,position,search]
    split <;> rfl
  rw [eq]
  have step : Build (width a) (insert j s) (fun x => j x+1) (0+1+1) :=
    (Build.saved (Set.mem_insert j s)).add (Build.literal _ (by omega)) (by
      intro x
      have h : j x < 2^a.d := position_bound lo hi x
      omega)
  have hit := (Build.literal (s := insert j s) z (by omega : z < 2^width a)).choose
    (bound_word lo hi length small) step (Build.literal 0 (Nat.two_pow_pos _))
  apply ((position_word lo hi length cap).bind hit).weaken
  unfold count
  have := a.positive
  nlinarith

include length cap in
theorem column (mem : position lo hi z ∈ s) :
    Build (width a) s (fun x =>
      Lookup.row (runs lo x) (position lo hi z x) + (z-delta lo hi (position lo hi z) x) + 1)
      (24*a.K) := by
  let j := position lo hi z
  have space := word_space a
  have p := Nat.two_pow_pos a.d
  have q := Nat.two_pow_pos (3*a.d)
  have address : Build (width a) s j 2 := (Build.saved mem).weaken (by decide)
  have rem := (Build.literal z (by omega : z < 2^width a)).sub (difference lo hi length address)
  have limit (x : Bits n) :
      Lookup.row (runs lo x) (j x) + (z - delta lo hi j x) + 1 < 2^width a := by
    have u := fits a
    have v := row_bound lo length x (j x)
    omega
  have start := (row lo length address).add rem (fun x => Nat.lt_of_succ_lt (limit x))
  exact (start.add (Build.literal _ (by omega)) limit).weaken (by have := a.positive;omega)

include length small cap in
theorem vertical : Build (width a) s (fun x => (result lo hi b z x).2) (count a) := by
  let j := position lo hi z
  have space := word_space a
  have eq : (fun x => (result lo hi b z x).2) = fun x =>
      if z < delta lo hi (fun _ => b) x then
        Lookup.row (runs lo x) (j x) + (z-delta lo hi j x) + 1 else 0 := by
    funext x
    simp only [result,Lookup.slot,j,delta,position,search]
    split <;> rfl
  rw [eq]
  have hit := (Build.literal (s := insert j s) z (by omega : z < 2^width a)).choose
    (bound_word lo hi length small) (column lo hi length cap (Set.mem_insert j s))
    (Build.literal 0 (Nat.two_pow_pos _))
  apply ((position_word lo hi length cap).bind hit).weaken
  unfold count
  have := a.positive
  nlinarith

end Fourier.Staircase.Profile.EdgeScan.Unsigned
