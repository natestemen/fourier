import Fourier.StaircaseStripBoxRates

/-!
# Strip to ordinary box slots in both directions

The linear combination of input columns is arbitrary. There is no
multiplicative error charge for the number of endpoint records or
for the number of tableaux appearing in an ideal expansion.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box.Bridge
open CliffordT CliffordT.Synthesis FiniteExterior

variable {a : Plan} {z b r o l h n : ℕ} {f : Fin l ↪ Fin h}
    {ι : Type} [Fintype ι] (X : ι → Case a z b r o f) (spare : r < a.K)
    (le : sizeBits b ≤ a.d+1) (K : Routine)

def compact (c : ι → ℂ) := ∑ i, c i • start (X i) spare
def expanded (c : ι → ℂ) := ∑ i, c i • finish (X i) spare

theorem action (K : Routine) (c : ι → ℂ) :
    ideal z f le spare (compact X spare c) = expanded X spare c := by
  simp only [compact,expanded,map_sum,map_smul,tableau _ spare le K]

structure Images (x y : Point n (wires a z b r h)) where
  weights : Logical n → ι → ℂ
  entry : ∀ ψ, x.view ψ = compact X spare (weights ψ)
  exit : ∀ ψ, y.view ψ = expanded X spare (weights ψ)

variable {x y : Point n (wires a z b r h)} (H : Images X spare x y)

def forward (le : sizeBits b ≤ a.d+1) (K : Routine) (H : Images X spare x y) : Slot x.view y.view where
  word := circuit z f le spare K
  error := l*tol a.r
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  clean ψ := by
    have h := accuracy z f le spare K (x.view ψ)
    rw [x.view.norm_map,H.entry,action _ _ _ K,← H.exit,← H.entry] at h
    exact h

def backward (le : sizeBits b ≤ a.d+1) (K : Routine) (H : Images X spare x y) : Slot y.view x.view where
  word := reverse (circuit z f le spare K)
  error := l*tol a.r
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  clean ψ := by
    rw [eval_reverse,← (eval _).isometry.dist_eq ((eval _).symm _) _,
      LinearIsometryEquiv.apply_symm_apply,dist_comm]
    exact (forward X spare le K H).clean ψ

variable {P : Machine.Program} {cs : List Call} {g time slots w cost p R : ℕ}
    {spec : Requests n (wires a z b r h)} {endPt : Point n (wires a z b r h)}

include H in
theorem expand (ok : l*tol a.r ≤ tol (localBits n p R))
    (run : Machine.Run P x.pc y.pc ((circuit z f le spare K).map Machine.token) cost)
    (tail : Body P spec p R y endPt cs g time slots w) :
    Body P spec p R x endPt cs ((circuit z f le spare K).length + g)
      (cost+time) (1+slots) w :=
  .piece (forward X spare le K H) run (by simpa only [Nat.cast_one,one_mul] using ok) tail

include H in
theorem compress (ok : l*tol a.r ≤ tol (localBits n p R))
    (run : Machine.Run P y.pc x.pc
      ((reverse (circuit z f le spare K)).map Machine.token) cost)
    (tail : Body P spec p R x endPt cs g time slots w) :
    Body P spec p R y endPt cs ((circuit z f le spare K).length + g)
      (cost+time) (1+slots) w := by
  rw [← reverse_length (circuit z f le spare K)]
  exact .piece (backward X spare le K H) run (by simpa only [Nat.cast_one,one_mul] using ok) tail

end Fourier.Staircase.Peel.Box.Bridge
