import Fourier.SweepStrip
import Fourier.StreamCut
import Fourier.OpenTransfer

/-!
# An open signed cell in the actual singleton network

The bottom input is an old strip, with a normalized placement of the
possible new match. Its remaining named assignments carry the opposite
character. Both output tableaux are unrestricted. The result reads
the preceding cut from the left tableau, applies the compressed cell,
and appends the signed strips on the two axes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents Strip StripSeed SignedInduction.Stream
open SignedInduction (entry)

variable {M r N : ℕ} {R : Shape M} {B : Shape N} (e : N = M+r)

def sweepAt (x : Space M r) (l : Label N) : ℂ :=
  suffix M r x (e ▸ l)

def rightAt (s : Orientation) (Q : Tableau R) (Z : Tableau B) : ℝ :=
  if v : Valid s R.val B.val then vector v e Q Z else 0

theorem sweep_placements {ι : Type} [Fintype ι] (s : Orientation) (Q : Tableau R)
    (a : ι → GroupN N) (inc : ∀ i, OldIncreasing M (a i))
    (x : ι → Tableau R → ℂ) (Y Z : Tableau B) :
    sweepAt e (∑ i, signedInput s (readMask e (a i)) (atRight Q (x i))) ⟨B,Y,Z⟩ =
      (rightAt e s Q Z : ℂ) * ∑ i, ∑ W : Tableau R,
        (entry s W Y (a i) : ℂ) * x i W := by
  subst N
  have eq (i : ι) : base (readMask (r := r) (M := M) rfl (a i)) = a i :=
    base_readMask _ _ (inc i)
  have he := sweep_sum s Q (fun i => readMask (r := r) (M := M) rfl (a i)) x Y Z
  simp only [eq] at he
  exact he

end Fourier.Young.Cut

namespace Fourier.DiagramWindow.OpenCell
open Contents Strip Young Young.StripSeed Young.SignedInduction Young.SignedInduction.Stream
open InputStrip (Placement)

variable {s : Orientation} {m n k h M r : ℕ}
  {K : Shape m} {R : Shape M} {S : Shape n} {B : Shape (n+h)}
  (start : m ≤ n) (len : M = m+k) (e : n+h = M+r)
  (v : Valid (dualSign s) K.val R.val)
  (V : Tableau K) (Q : Tableau R) (g : GroupN n)

def prepare : Cut.Space M r :=
  ∑ p : Placement k h,
    Cut.signedInput s (Cut.readMask e (Placement.run start len g p))
      (Cut.atRight Q fun W => ((p.weight (dualSign s) * vector v len V W : ℝ) : ℂ))

theorem sweep_cell (inc : OldIncreasing m g) (T : Tableau S) (Y Z : Tableau B)
    (pre : Extends T Y) :
    Cut.sweepAt e (prepare start len e v V Q g) ⟨B,Y,Z⟩ =
      (Cut.rightAt e s Q Z : ℂ) * ((suffix (dualSign s) T Y : ℂ) *
        coefficient s h K.val R.val S.val B.val * (entry s V T g : ℂ)) := by
  rw [prepare, Cut.sweep_placements e s Q (Placement.run start len g)
    (fun p => Placement.run_old_increasing start len g p inc), sum_cell start len v V T g Y pre]

theorem sweep_full (inc : OldIncreasing m g) (Y Z : Tableau B) :
    let U := take Y (Nat.le_add_right n h)
    Cut.sweepAt e (prepare start len e v V Q g) ⟨B,Y,Z⟩ =
      (Cut.rightAt e s Q Z : ℂ) * ((suffix (dualSign s) U.2 Y : ℂ) *
        coefficient s h K.val R.val U.1.val B.val * (entry s V U.2 g : ℂ)) :=
  sweep_cell start len e v V Q g inc _ Y Z (take_extends _ _)

end Fourier.DiagramWindow.OpenCell
