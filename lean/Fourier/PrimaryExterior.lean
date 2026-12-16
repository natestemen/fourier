import Fourier.PrimaryResolved
import Fourier.RibbonRun

/-!
# The opposite-sign primary encounters use exterior circuits

Each mixed pair is resolved in the order fixed by its trace.
The fixed signs and all nominal lengths, including zeros, come
from the public encounter and the actual stored shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Contents.Reading.Bank Carrier.Circuit Layout
open DiagramWindow.Ribbon (sequence sequence_exact)

variable {N a b z : ℕ} {P : Plan N} (B : Shape N) {v : Tableau B → ℂ}

def Pair.physical (p : Pair) (B : Shape N) (a : ℕ) :=
  sequence B p.weight a p.sign p.ribbons

theorem Pair.physical_exact (p : Pair) (fit : p.Fits N a)
    (opp : p.sign false ≠ p.sign true) (sig : p.Signed (young B) a v) :
    p.physical B a v = young B (p.program N a).perm v := by
  apply sequence_exact
  intro before pre x y after call
  have mem : (Move.mk pre x y) ∈ p.ribbons := by rw [call];simp
  obtain ⟨ex,ey⟩ := p.ribbons_pair mem
  rw [(row_slots ex).1,(row_slots ey).1]
  exact ⟨opp,p.operands (young_law B) fit sig call⟩

def useExterior (z : ℕ) (E : EqualKernel P b (Tableau B)) : Kernel P b (Tableau B) :=
  fun A _ m v =>
    if h : Fits A m then
      if m.same z then E A m h v else (pair A m z).physical B (startAt A m) v
    else v

theorem exterior_correct (sch : Schedule b) (small : P.x + P.y ≤ b) (pos : 0 < z)
    {E : EqualKernel P b (Tableau B)} (equal : EqualCorrect (young B) z E) :
    Correct (young B) z (useExterior B z E) := by
  apply sufficient sch small pos
  intro A p m h v words
  rw [useExterior,dif_pos h]
  split
  next same => exact equal _ _ _ _ same words
  next opp =>
    have ne : (pair A m z).sign false ≠ (pair A m z).sign true :=
      fun e => opp ((m.same_iff z).mpr e)
    rw [Pair.physical_exact B _ (words.fit h) ne words.pair_signed]
    exact congrArg (fun p => young B p v) (words.mixed_perm h)

theorem exterior_clean (sch : Schedule b) (small : P.x + P.y ≤ b)
    (pos : 0 < z) {E : EqualKernel P b (Tableau B)}
    (equal : EqualCorrect (young B) z E) (v : Tableau B → ℂ) :
    circuit (young B) z (useExterior B z E) v = put (blank _) (young B P.perm v) :=
  clean (young_law B) sch small (exterior_correct B sch small pos equal) v

end Fourier.Primary
