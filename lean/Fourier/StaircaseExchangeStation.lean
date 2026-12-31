import Fourier.StaircaseExchangeBundle

/-!
# A common cell word and the two layout adapters

The input of a slot is an arbitrary superposition on the current
cut. An adapter is tested only against its own change of encoding.
No invariance of a code space under the approximate walk is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Staircase.Cauchy

variable {ι : Type} [Fintype ι] {U V : ι → Frame} {n m t N p r : ℕ}

structure Station (T : Row m U V) (n : ℕ) (δ : ℝ) where
  word : Circuit n
  input : Family U → T.Sector → State n
  output : Family V → T.Sector → State n
  norm : ∀ {a b : ℕ} (tag : T.Sector ↪ Bits a) (E : Layout U b) (x : Family U),
    ‖Hardware.pack tag (input x)‖ = ‖code E x‖
  step : ∀ x i, dist (eval word (input x i)) (output (T.step x) i) ≤ δ*‖input x i‖

abbrev precision (N p r m : ℕ) := tol (Sweep.allocation N p r m).r

private def assemble (T : Row m U V) (small : m ≤ 2*N) (p r : ℕ)
    (G : Circuit (Deck.qubits (Sweep.allocation N p r m)))
    (acts : ∀ {u v : Frame} (w : Tick m u v) (x : u.Data) (i : w.Sector),
      dist (eval G (w.enter small p r x i)) (w.leave small p r (w.step x) i) ≤
        tol (Sweep.allocation N p r m).r * ‖w.enter small p r x i‖) :
    Station T (capacity N p r m) (precision N p r m) where
  word := G
  input := T.input small p r
  output := T.output small p r
  norm tag E x := T.first_mass small p r tag E x
  step x i := acts (T i.1) (x i.1) i.2

def station (T : Row m U V) (small : m ≤ 2*N) (p r : ℕ) (L : Synthesis.Routine) :
    Station T (capacity N p r m) (precision N p r m) :=
  assemble T small p r (Deck.word (Sweep.allocation N p r m) L)
    (fun {_ _} => Tick.accuracy small p r L)

theorem precision_le :
    precision N p r m + precision N p r m + precision N p r m ≤ tol (localBits N p r) := by
  have b : precision N p r m ≤ tol (localBits N p r+2) := by
    apply one_div_le_one_div_of_le (by positivity : (0:ℝ) < 2^(localBits N p r+2))
    exact pow_le_pow_right₀ (by norm_num) (Nat.add_le_add_left (Nat.le_add_right 2 _) _)
  have e : 4*tol (localBits N p r+2) = tol (localBits N p r) := by unfold tol;rw [pow_add];ring
  linarith only [b,e,tol_nonneg (localBits N p r+2)]

namespace Station
variable {T : Row m U V} {δ : ℝ} (S : Station T n δ)

structure Adapters (E : Layout U (n+t)) (F : Layout V (n+t)) where
  tag : T.Sector ↪ Bits t
  before : Circuit (n+t)
  after : Circuit (n+t)
  enter : ∀ x, dist (eval before (code E x)) (Hardware.pack tag (S.input x)) ≤ δ*‖code E x‖
  leave : ∀ y, dist (eval after (code F y)) (Hardware.pack tag (S.output y)) ≤ δ*‖code F y‖

namespace Adapters
variable {S} {E : Layout U (n+t)} {F : Layout V (n+t)} (a : S.Adapters E F)

def program := Hardware.framed t S.word a.before a.after

theorem gates : a.program.length = S.word.length + (a.before.length+a.after.length) := by
  rw [program,Hardware.cost];omega

theorem bound (pos : 0 ≤ δ) (x : Family U) :
    dist (eval a.program (code E x)) (code F (T.step x)) ≤ (δ+δ+δ)*‖code E x‖ := by
  refine Hardware.frame_error a.tag (S.input x) (S.output (T.step x)) pos (S.step x)
    (S.norm _ _ _) (a.enter x) ?_
  simpa only [T.preserve E F] using a.leave (T.step x)

end Adapters
end Station
end Fourier.Staircase.Exchange.OpenRun
