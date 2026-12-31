import Fourier.StaircaseWeightBridge
import Fourier.CarrierSaved

/-!
# Saving a block and restoring it directly from its final filling

Only individual bands need an action at the intermediate cut.  An action of
the whole block is used at the input and again after the two output
permutations.  The final identity holds on arbitrary ambient vectors, with
the saved shape and original tableau summed coherently.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading Strip Carrier Carrier.Circuit

variable {n w : ℕ} {X Y Z : Type} (A : Shape n) (d e : ℕ → Orientation)

abbrev CutActions (n : ℕ) (Y : Type) :=
  (A : Shape n) → (j : ℕ) → Action (area A j) Y

def cutSweep (E : CutActions n Y) (js : List ℕ) (v : Unit → Y → ℂ) :=
  js.foldl (fun u j => Carrier.Circuit.shift (E A j)
    (exchangeSeeds (d j) (e j) (area A j)) u) v

variable {D : Action n X} {E : CutActions n Y} {F : Action n Z}
    {L : (X → ℂ) →ₗ[ℂ] Y → ℂ} {K : (Y → ℂ) →ₗ[ℂ] Z → ℂ}

/-- What the first region needs to intertwine. The band and its
transported copy are indexed by the same original band number. -/
def AtCut (w : ℕ) (D : Action n X) (E : CutActions n Y)
    (L : (X → ℂ) →ₗ[ℂ] Y → ℂ) : Prop :=
  ∀ (A : Shape n) (j : ℕ), j < ranks w → Across (intervalAction A D j) (E A j) L

theorem sweep_transport (law : Law D)
    (atCut : ∀ j < ranks w, Across (intervalAction A D j) (E A j) L)
    (js : List ℕ) (bounds : ∀ j ∈ js, j < ranks w) (u : Unit → X → ℂ) :
    cutSweep A d e E js (parallel Unit L u) =
      parallel Unit L (sweep A d e D js u) := by
  induction js generalizing u with
  | nil => rfl
  | cons j js ih =>
    have sub : Law (intervalAction A D j) :=
      law.restrict (band .horizontal (first j) (width j) A).embed
    rw [cutSweep,List.foldl_cons,(atCut j (bounds j List.mem_cons_self)).shift_eq sub]
    exact ih (fun k hk => bounds k (List.mem_cons_of_mem _ hk)) (turn A d e D j u)

def seeds (w : ℕ) (d : ℕ → Orientation) (A : Shape n) : Tableau A := chunk A d (ranks w)

/-- The memory coordinate determines the list of bands and their ranks.
The extraction capacities, in contrast, are common by `job_calls`. -/
def pivot (w : ℕ) (E : CutActions n Y) (v : Memory n → Y → ℂ) : Memory n → Y → ℂ
  | none => v none
  | some a => cutSweep a.1 d e E (ranked a.1 w) (put () (v (some a))) ()

/-- Only the shape in this memory slot determines which actions are needed. -/
def Selected (w : ℕ) (D : Action n X) (E : CutActions n Y)
    (L : (X → ℂ) →ₗ[ℂ] Y → ℂ) (a : Memory n) : Prop :=
  ∀ r : Index n, a = some r → ∀ j < ranks w, Across (intervalAction r.1 D j) (E r.1 j) L

theorem pivot_at (fit : n ≤ w) (law : Law D) (v : X → ℂ) (a : Memory n)
    (sel : Selected w D E L a) :
    pivot d e w E (fun _ => L (saved D (seeds w d) v a)) a =
      L (saved D (seeds w e) v a) := by
  cases a with
  | none =>
    change L (saved D _ v none) = L (saved D _ v none)
    rw [saved_none _ _ _ law,saved_none _ _ _ law]
  | some a =>
    change cutSweep a.1 d e E (ranked a.1 w) (put () (L (saved D _ v (some a)))) () =
      L (saved D _ v (some a))
    rw [← parallel_put,sweep_transport _ _ _ law (sel a rfl) _ (fun j hj => (ranked_mem _ _ _).mp hj)]
    let S : (X → ℂ) →ₗ[ℂ] X → ℂ := scale a.1 • LinearMap.id
    have ac : Across D D S := fun g z => (D g).map_smul _ _
    have it := carry S (orbit_copy D v law a.2) (fun g i => ac g _)
    have eq := ranked_change a.1 d e _ _ fit it
    rw [saved_at _ _ _ law, saved_at _ _ _ law]
    change L ((sweep a.1 d e D (ranked a.1 w)
      (put () ((S ∘ orbit D v a.2) (chunk a.1 d (ranks w))))) ()) = _
    rw [eq, put, if_pos rfl]
    rfl

/-- The pivot has the same effect as having installed the final seed at
the start. The equality includes the full saved shape and tableau. -/
theorem pivot_saved (fit : n ≤ w) (law : Law D) (atCut : AtCut w D E L) (v : X → ℂ) :
    pivot d e w E (parallel (Memory n) L (saved D (seeds w d) v)) =
      parallel (Memory n) L (saved D (seeds w e) v) := by
  funext a
  have branch (f : Memory n → Y → ℂ) :
      pivot d e w E f a = pivot d e w E (fun _ => f a) a := by
    cases a <;> rfl
  rw [branch]
  exact pivot_at d e fit law v a (E := E) (L := L) (fun r _ => atCut r.1)

/-- Direct restoration after the output permutations. There is no second
set of band extractions, even on a superposition of different shapes. -/
theorem restore_final (fit : n ≤ w) (law : Law D) (atCut : AtCut w D E L)
    (atEnd : Across D F (K.comp L)) (v : X → ℂ) :
    Carrier.Circuit.shift F (save (seeds w e))
      (parallel (Memory n) K
        (pivot d e w E (parallel (Memory n) L (saved D (seeds w d) v)))) =
      put none (K (L v)) := by
  rw [pivot_saved d e fit law atCut]
  exact atEnd.save_restore law (seeds w e) v

end Fourier.Staircase.Bands
