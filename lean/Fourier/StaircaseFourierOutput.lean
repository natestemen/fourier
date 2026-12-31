import Fourier.StaircaseFourierRegion

/-!
# Exact intermediate views for the two top-width permutation requests

Each side is undone on its own tableau. The saved file stays in the
address until both permutations have finished, then the direct
restoration returns the binary output with a blank file.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT
variable {b n q Q : ℕ} {R : Type} [Fintype R] {s : Orientation}

inductive Stage | sorted | first | both

def atStage (y : Stage) (x : Source b R) (z : Tag b R) : GroupN z.1.val → ℂ :=
  let u := branch z.2.2
  match y with
  | .sorted => sortedAt true x z
  | .first => Cut.input u.image 1 (savedAt true x z)
  | .both => savedAt true x z

theorem atStage_ip (y : Stage) (x v : Source b R) :
    (∑ z, ip (atStage y x z) (atStage y v z)) = inner ℂ x v := by
  cases y <;> simp only [atStage,input_ip,saved_ip,sorted_ip]

def lastField (E : Maps b R s q) (y : Stage) (x : Source b R) (z : Tag b R) :=
  (E z).placed (Chunks.exitPos z.1.val).reach (atStage y x z)

def lastBundle (E : Maps b R s q) (y : Stage) : Source b R →ₗᵢ[ℂ] Bundle b R q :=
  Chunks.fromInner (fun x => WithLp.toLp 2 (lastField E y x)) (by
    intro x v
    rw [PiLp.inner_apply]
    exact (show (∑ z, inner ℂ (lastField E y x z) (lastField E y v z)) = inner ℂ x v by
      simp only [lastField,placed_ip,atStage_ip]))

def lastView (A : Address b R q Q) (E : Maps b R s q) (y : Stage) :=
  (store A).comp (lastBundle E y)

theorem sorted_view (A : Address b R q Q) (E : Maps b R s q) :
    lastView A E .sorted = view A E true true := rfl

theorem start_view (E : Maps b R s q) (x : Source b R) (z : Tag b R) :
    field E false false x z = (E z).atCut (.start z.1.val)
      (sortedAt false x z ∘ native s z.1.val) := by
  have h (n : ℕ) (v : GroupN n → ℂ) : anyCut s (.start n) v = v ∘ native s n := by
    change anyCut s (.of_ready (ready_initial n n)) v = _
    rw [anyCut_public s (ready_initial n n),cutMap_initial]
  change (E z).atCut (.start _) (anyCut s (.start _) _) = _
  rw [h]

def coeff (y : Stage) (x : Source b R) (z : Tag b R) := fourier z.1.val (atStage y x z)

theorem terminal_view (E : Maps b R s q) (y : Stage) (x : Source b R) (z : Tag b R) :
    lastField E y x z = (E z).atCut (Chunks.exitPos z.1.val).reach
      (coeff y x z ∘ (Chunks.terminalEquiv s z.1.val).symm) := by
  apply congrArg ((E z).atCut (Chunks.exitPos z.1.val).reach)
  funext i
  obtain ⟨l,rfl⟩ := (Chunks.terminalEquiv s z.1.val).surjective i
  rw [Function.comp_apply,Equiv.symm_apply_apply]
  exact Chunks.terminal s (atStage y x z) l

theorem domain_action (x : Source b R) (z : Tag b R) :
    coeff .first x z = Cut.output 1 (branch z.2.2).domain⁻¹ (coeff .sorted x z) := by
  simp only [coeff,atStage,sortedAt,Cut.output_at,Cut.input_mul,one_mul,inv_mul_cancel]

theorem image_action (x : Source b R) (z : Tag b R) :
    coeff .both x z = Cut.output (branch z.2.2).image⁻¹ 1 (coeff .first x z) := by
  simp only [coeff,atStage,Cut.output_at,Cut.input_mul,one_mul,inv_mul_cancel,Cut.input_one]

def released (x : Source b R) (d : Fin (b+1)) (u : R) :=
  Bands.Bank.restoreAll (b/M) (outgoing d.val b) Cut.Axes.after (ids b)
    (fun f => coeff .both x ⟨d,u,f⟩)

theorem clean_output (x : Source b R) (d : Fin (b+1)) (u : R) :
    released x d u = put (Contents.Reading.Bank.blank _)
      (fun l => Young.unitary (canonical b) x (⟨d,l⟩,u)) :=
  Bands.Bank.direct_clear Cut.Axes.after (b/M) law equivariant (ids b) (once b) (Chunks.sector x d u)

end Fourier.Staircase.Transform
