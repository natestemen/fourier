import Fourier.SecondaryExterior

/-!
# Clean secondary carrier circuit using exterior gates

Both lists are evaluated by folds. The first fold follows band
crossings in one stage and the second follows the public schedule.
At every prefix their inputs agree with the signed-state theorem.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Exterior
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit Layout
open Chunks
open DiagramWindow.Ribbon (fold_eq)
variable {N v j s : ℕ} {P : Plan N} (B : Shape N) (A : Shapes P v j)

def runStages (s : ℕ) (z : Tableau B → ℂ) :=
  let ids := initial false s j
  ((schedule s j).foldl (pass B A (physical B A) ids) (ids,fun _ => false,z)).2.2

def runBranch (s : ℕ) (m : File P v j) (z : Tableau B → ℂ) :=
  if h : Full m then runStages B (savedShapes m h) s z else z

def program (P : Plan N) (v s j : ℕ) (z : Tableau B → ℂ) : File P v j → Tableau B → ℂ :=
  let mem := store 0 (family P v (young B) false) (keys j) z
  clear 0 (family P v (young B) true) (keys j) (fun m => runBranch B s m (mem m))

variable (sch : v < 2^s) (left : P.x ≤ v*j) (right : P.y ≤ v*j)
    (m : File P v j) (full : Full m) (z : Tableau B → ℂ)

include sch left right in
theorem runStages_eq :
    let A := savedShapes m full
    let input := store 0 (family P v (young B) false) (keys j) z m
    runStages B A s input = panel (young B) A s input := by
  let ids := initial false s j
  let a := savedShapes m full
  let raw := store 0 (family P v (young B) false) (keys j) z m
  let start : Frame B := (ids,fun _ => false,raw)
  have eq : (schedule s j).foldl (pass B a (physical B a) ids) start =
      (schedule s j).foldl (pass B a (ideal B a) ids) start := by
    apply fold_eq
    rintro prev ⟨q,ms⟩ tail step
    rw [show start = (ids,fun _ => false,raw) from rfl,pass_fold,pass,pass]
    refine congrArg (fun w : Tableau B → ℂ =>
      (advance (advance ids (moves prev)) ms,q,w)) ?_
    apply fold_eq
    intro before m' after call
    rw [ideal_fold]
    have here : Occurs s j prev q before m' := ⟨tail,after,by rw [← call,step]⟩
    exact physical_eq B sch left right m full z m' here
  dsimp only [runStages]
  rw [eq,show start = (ids,fun _ => false,raw) from rfl,pass_fold]
  rfl

include sch left right in
theorem program_eq :
    program B P v s j z =
      Chunks.circuit (young B) P v s j z := by
  unfold program Chunks.circuit
  dsimp only
  apply congrArg (clear 0 (family P v (young B) true) (keys j))
  funext m
  rw [runBranch,branch]
  split
  next full => exact runStages_eq B sch left right m full z
  next => rfl

include sch left right in
theorem clean :
    program B P v s j z = put (blank _) (young B P.perm z) := by
  rw [program_eq B sch left right]
  exact Chunks.clean (young_law B) sch left right z

end Fourier.Secondary.Exterior
