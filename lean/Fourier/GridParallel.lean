import Fourier.GridRounds

/-!
# One chronological grouped circuit on all size and memory branches

A round enters every band pair, acts on the simultaneous signed
subspace and restores both sets of slab coordinates. The reference
is carried through all three maps. Each promise below is checked on
the actual ideal prefix, without conditioning on a measurement.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Contents Contents.Reading.Bank Layout Strip Geometry Arbitrary Carrier.Circuit

variable {n b : ℕ} {k : Site b} {ks : List (Site b)} {s : Orientation}
    {C : Cuts n b} {R : Type}

abbrev Joint (C : Cuts n b) (s : Orientation) (R : Type) :=
  (d : Fin (n+1)) → R → (m : Record d.val b) → Space s (C d m).path (C d m).pending

def sector (x : EuclideanSpace ℂ (Input n R)) (d : Fin (n+1)) (r : R) (g : GroupN d.val) :=
  x (⟨d,g⟩,r)

def waveAt (C : Cuts n b) (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) : Joint C s R :=
  fun d r m => branch s (C d m).reach (sector x d r) m

namespace Round

variable (a : Round n b k) (sch : Schedule b)

def enter (v : Joint a.src s R) : Joint a.src s R :=
  fun d r m => (a.window d m).launch s (v d r m)

def meets (v : Joint a.src s R) :=
  ∀ d r m, (a.window d m).Signed s (v d r m)

def process (v : Joint a.src s R) : Joint a.dst s R :=
  fun d r m => groupedGrid sch d.val s (a.window d m) (v d r m)

def leave (v : Joint a.dst s R) : Joint a.dst s R :=
  fun d r m => (a.window d m).restore s (v d r m)

def run (v : Joint a.src s R) := a.leave (a.process sch (a.enter v))

include sch in
theorem ready (x : EuclideanSpace ℂ (Input n R)) :
    a.meets (a.enter (waveAt a.src s x)) := by
  intro d r m
  have h := (a.window d m).signed s sch (sector x d r)
  rw [a.file] at h
  exact h

theorem advance (x : EuclideanSpace ℂ (Input n R)) :
    a.run sch (waveAt a.src s x) = waveAt a.dst s x := by
  funext d r m
  have h := cross_branch sch (grouped_correct sch d.val s) (a.window d m) (sector x d r)
  rw [a.file] at h
  exact h

end Round

namespace Program
variable (sch : Schedule b)

def eval {C : Cuts n b} {ks : List (Site b)} (t : Program n b C ks) :
    Joint C s R → Joint (endCuts n b) s R :=
  match t with
  | .done => id
  | .next a tail => fun v => eval tail (a.run sch v)

def safe {C : Cuts n b} {ks : List (Site b)} (t : Program n b C ks) :
    Joint C s R → Prop :=
  match t with
  | .done => fun _ => True
  | .next a tail => fun v => a.meets (a.enter v) ∧ safe tail (a.run sch v)

theorem prefixes (t : Program n b C ks) (x : EuclideanSpace ℂ (Input n R)) :
    t.safe sch (waveAt C s x) ∧ t.eval sch (waveAt C s x) = waveAt (endCuts n b) s x := by
  induction t with
  | done => exact ⟨trivial,rfl⟩
  | next a tail ih =>
    simp only [safe,eval,a.advance]
    exact ⟨⟨a.ready sch x,ih.1⟩,ih.2⟩

end Program

variable (sch : Schedule b) (small : n ≤ b)

def saveAll (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :
    Joint (startCuts sch small) s R := fun d r m =>
  wire s (initial d.val d.val) (rearranged sch (atSize small d) m)
    (store b (actions b s (.start d.val)) (keys b) (sector x d r ∘ native s d.val) m)

theorem saveAll_eq (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :
    saveAll sch small s x = waveAt (startCuts sch small) s x := by
  funext d r m
  have h : anyCut s (.start d.val) (sector x d r) = sector x d r ∘ native s d.val := by
    change anyCut s (.of_ready (ready_initial d.val d.val)) _ = _
    rw [anyCut_public s (ready_initial d.val d.val),cutMap_initial]
  rw [saveAll,← h]
  exact branch_relist s (.start d.val) (sector x d r) m (rearranged sch (atSize small d) m)

def clearAll (v : Joint (endCuts n b) s R) : Joint (endCuts n b) s R := fun d r =>
  clear b (actions b s (.of_ready (end_ready d.val))) (keys b) (v d r)

def afterGrid (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :=
  clearAll ((program sch small).eval sch (saveAll sch small s x))

def terminalEquiv (s : Orientation) (n : ℕ) : Label n ≃ (grid s).Cut (finalPath n n) [] :=
  (outputs s n).trans (chainsEquiv (grid s) n n).symm

def blankOut (b : ℕ) (s : Orientation) (y : EuclideanSpace ℂ (Output n R)) :
    Joint (endCuts n b) s R := fun d r =>
  put (blank _) (fun z => y (⟨d,(terminalEquiv s d.val).symm z⟩,r))

theorem every_round (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :
    (program sch small).safe sch (saveAll sch small s x) := by
  rw [saveAll_eq]
  exact ((program sch small).prefixes sch x).1

variable [Fintype R]

theorem release_eq (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :
    clearAll (waveAt (endCuts n b) s x) = blankOut b s (unitary (canonical n) x) := by
  funext d r
  refine (branch_clear b s (.of_ready (end_ready d.val)) (sector x d r)).trans ?_
  apply congrArg (put (blank _))
  funext z
  obtain ⟨l,rfl⟩ := (terminalEquiv s d.val).surjective z
  rw [Equiv.symm_apply_apply]
  exact terminal s (sector x d r) l

theorem synchronized (s : Orientation) (x : EuclideanSpace ℂ (Input n R)) :
    afterGrid sch small s x = blankOut b s (unitary (canonical n) x) := by
  rw [afterGrid,saveAll_eq,((program sch small).prefixes sch x).2,release_eq]

end Fourier.RectangleSchedule.UnitGrid.Chunks
