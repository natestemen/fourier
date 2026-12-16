import Fourier.RibbonRun
import Fourier.SecondaryAudit

/-!
# Executing every secondary crossing with the signed exterior circuit

Each crossing expands to the public list of its row/column pairs.
The ordinal of a pair in that list determines its exact input.
A complete saved file supplies the two sign hypotheses at that step.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Exterior
open Young Young.Cut.Panel Contents Carrier.Circuit DiagramWindow.Ribbon Layout
open Chunks

variable {N v j s : ℕ} {P : Plan N} (B : Shape N) (A : Shapes P v j)

def physical (q : Slot → Bool) (z : Tableau B → ℂ) (m : Move) :=
  let c := Crossing.mk q m
  sequence B (c.length A) (c.base A) c.sign (c.ribbons v) z

def ideal (q : Slot → Bool) (z : Tableau B → ℂ) (m : Move) :=
  young B ((Crossing.mk q m).execute A P.a).perm z

theorem ideal_fold (q : Slot → Bool) (ms : List Move) (z : Tableau B → ℂ) :
    ms.foldl (ideal B A q) z = young B (execute A P.a (marked q ms)).perm z := by
  induction ms generalizing z with
  | nil => exact ((young_law B).one _).symm
  | cons m ms ih =>
    rw [List.foldl_cons,ih,ideal,marked,marked,List.map_cons,execute,Benes.Program.perm,(young_law B).mul]

variable (sch : v < 2^s) (left : P.x ≤ v*j) (right : P.y ≤ v*j)
    (m : File P v j) (full : Full m)
    (z : Tableau B → ℂ) {prev : List Stage} {q : Slot → Bool} {ms : List Move}

include sch left right in
theorem physical_eq (m' : Move) (atBand : Occurs s j prev q ms m') :
    let A := savedShapes m full
    let input := atMove (young B) m full s prev q ms z
    physical B A q input m' = ideal B A q input m' := by
  obtain ⟨p,x,y⟩ := m'
  apply sequence_exact
  intro before pre i k after call
  obtain ⟨r,nd,fit,hx,hy,mix⟩ := ready (young B) m full (young_law B) sch
    (covers _ sch left right) atBand z
  exact (Crossing.mk q ⟨p,x,y⟩).operands (savedShapes m full) (young_law B) mix
    (r := r) nd fit hx hy call

theorem advance_append (xs : List Slot) (p q : List Move) :
    advance xs (p ++ q) = advance (advance xs p) q := by
  induction p generalizing xs with
  | nil => rfl
  | cons m ms ih => rw [List.cons_append,advance,advance,ih]

abbrev Frame (B : Shape N) := List Slot × (Slot → Bool) × (Tableau B → ℂ)
abbrev Step (B : Shape N) := (Slot → Bool) → (Tableau B → ℂ) → Move → Tableau B → ℂ

def enter (ids : List Slot) (f : Frame B) (q : Slot → Bool) :=
  Seeds.layer (carriers (young B) P.a (volume A) f.1) f.2.1 q ids f.2.2

def pass (op : Step B) (ids : List Slot) (f : Frame B) (s : Stage) : Frame B :=
  (advance f.1 s.moves,s.vertical,s.moves.foldl (op s.vertical) (enter B A ids f s.vertical))

theorem pass_fold (ids xs : List Slot) (d : Slot → Bool) (ss : List Stage) (z : Tableau B → ℂ) :
    ss.foldl (pass B A (ideal B A) ids) (xs,d,z) =
      (advance xs (moves ss),final d ss,process (young B) A ids P.a xs d ss z) := by
  induction ss generalizing xs d z with
  | nil => rfl
  | cons s ss ih =>
    rw [List.foldl_cons,pass,ideal_fold,ih,process,final,
      show moves (s :: ss) = s.moves ++ moves ss from rfl,advance_append]
    simp only [crossings,List.flatMap_cons,List.flatMap_nil,List.append_nil,marked,enter]

end Fourier.Secondary.Exterior
