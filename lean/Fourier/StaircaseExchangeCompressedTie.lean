import Fourier.StaircaseExchangeCompressedCut

/-!
# Substitution into the horizontal and transposed tie programs

The two words remain unchanged by isolating an endpoint, transposing
the terminal block and fixing the earlier filling. In particular the
public capacity lemma proved on the primary branch remains valid at
the actual point where each pending word runs.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Compressed
open Contents Young Young.Cut.Panel Strip

variable {N n k q x b m v j s : ℕ} {xs ys : List ℕ}

/-- The active widths are functions of b. The public split x limits
only the lists of paid chunks on each side. -/
def middleAction (b x m : ℕ) : Center :=
  fun V start B P last size l r _ _ _ => seeded V start B P last size l r b x m

variable (hx : x ≤ b) (big : M ≤ b)
    (lcap : xs.length ≤ Exchange.slots b m) (rcap : ys.length ≤ Exchange.slots b m)

include hx big lcap rcap

theorem endBlock_eq {P : Plan (n+k)} (inside : Within x b P)
    (V : Series (n+k) q) (start : V.cut 0 = n) (B : Shape (n+k)) :
    endBlock (middleAction b x m) V start B P xs ys (blockWidth b) (chunks b) (bands b) =
      endBlock (@Exchange.seeded) V start B P xs ys (blockWidth b) (chunks b) (bands b) := by
  funext u Y
  rw [endBlock,endBlock]
  split
  · dsimp only [middleAction]
    rw [seeded_eq _ _ _ _ _ _ _ _ hx big inside lcap rcap]
  · rfl

theorem sized_eq {P : Plan N} (inside : Within x b P) (eq : n+k = N)
    (V : Series N q) (start : V.cut 0 = n) (B : Shape N) :
    sized (middleAction b x m) eq V start B P xs ys (blockWidth b) (chunks b) (bands b) =
      sized (@Exchange.seeded) eq V start B P xs ys (blockWidth b) (chunks b) (bands b) := by
  subst N
  exact endBlock_eq hx big lcap rcap inside V start B

theorem horizontal_eq {P : Plan N} (inside : Within x b P)
    (B : Shape N) (pos : 0 < q) :
    horizontal (middleAction b x m) B P xs ys (blockWidth b) (chunks b) (bands b) q pos =
      horizontal (@Exchange.seeded) B P xs ys (blockWidth b) (chunks b) (bands b) q pos :=
  sized_eq hx big lcap rcap inside _ _ _ B

theorem terminal_eq {P : Plan N} (inside : Within x b P)
    (B : Shape N) (pos : 0 < q) (d : Orientation) :
    terminal (middleAction b x m) B P xs ys (blockWidth b) (chunks b) (bands b) q pos d =
      terminal (@Exchange.seeded) B P xs ys (blockWidth b) (chunks b) (bands b) q pos d := by
  funext u
  cases d <;> rw [terminal,terminal,horizontal_eq hx big lcap rcap inside]

theorem resized_eq {P : Plan N} (inside : Within x b P) (eq : n+k = N)
    (B : Shape N) (finish : P.c = n) (pos : 0 < q) (d : Orientation) :
    resized (middleAction b x m) eq B P finish xs ys (blockWidth b) (chunks b) (bands b) q pos d =
      resized (@Exchange.seeded) eq B P finish xs ys (blockWidth b) (chunks b) (bands b) q pos d := by
  subst N
  funext u T
  change sliceTie _ B P finish xs ys _ _ _ q pos d u T = sliceTie _ B P finish xs ys _ _ _ q pos d u T
  rw [sliceTie,sliceTie,terminal_eq hx big lcap rcap (P := Primary.trimPlan P finish.le) inside]

theorem virtual_eq {P : Plan N} (inside : Within x b P)
    (B : Shape N) (pos : 0 < q) (d : Orientation) :
    virtualWith (middleAction b x m) B (blockWidth b) (chunks b) (bands b) q pos P xs ys d =
      virtual B (blockWidth b) (chunks b) (bands b) q pos P xs ys d :=
  resized_eq hx big lcap rcap inside _ _ _ _ _

end Fourier.Staircase.Exchange.Compressed
