import Fourier.StaircaseSweepModes
import Fourier.StaircaseExteriorRounded

/-!
# The two signs on the exterior codes of a packed cell

When the signed sector uses a transposed diagram, the decoration
contributes one sign before the common exterior power and one sign
after it. Both are accounted for in the port isometries.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep.Marks
open DiagramWindow Exterior CliffordT Particle.Tagged

def signs {ι : Type} [DecidableEq ι] (f : ι → ℤˣ) : Matrix ι ι ℂ :=
  Matrix.diagonal fun i => ((f i : ℤ) : ℂ)

theorem square {ι : Type} [Fintype ι] [DecidableEq ι] (f : ι → ℤˣ) :
    signs f * signs f = 1 := by
  ext i j
  rw [signs,Matrix.diagonal_mul]
  by_cases e : i = j
  · subst j
    simp only [Matrix.diagonal_apply_eq,Matrix.one_apply_eq]
    rcases Int.units_eq_one_or (f i) with h|h <;> simp [h]
  · simp [e]

theorem columns {ι : Type} [Fintype ι] [DecidableEq ι] (f : ι → ℤˣ) :
    (signs f)ᴴ * signs f = 1 := by
  have h : (signs f)ᴴ = signs f := by
    ext i j
    rw [Matrix.conjTranspose_apply]
    by_cases e : i = j <;> simp [signs,e,Ne.symm]
  rw [h,square]

variable {R S : YoungDiagram} (c : Compatible R S) (h : ℕ)
    (v : Option (window c).Physical)

def before : (window c).In h → ℤˣ :=
  match v with
  | none => fun _ => 1
  | some t => t.colSign

def after : (window c).Out h → ℤˣ :=
  match v with
  | none => fun _ => 1
  | some t => t.rowSign

def core : Matrix ((window c).Out h) ((window c).In h) ℂ := (tile c h v).compressed

theorem factor : core c h v =
    signs (after c h v) * (window c).block h * signs (before c h v) := by
  cases v with
  | some => rfl
  | none =>
    change (window c).block h = _
    ext i j
    simp [signs,after,before]

theorem pass : (window c).block h * signs (before c h v) =
    signs (after c h v) * core c h v := by
  rw [factor,← Matrix.mul_assoc,← Matrix.mul_assoc,square,Matrix.one_mul]

variable {a : FiniteExterior.Plan} {q : ℕ} {h : ℕ} (le : Fintype.card (window c).Forced ≤ h)
    (w : (window c).Placement a) (fit : data a ≤ q) (hk : residual c h ≤ a.K)

def load (x : Space ((window c).In h)) : State q :=
  DiagramWindow.entry c le w fit hk ((signs (before c h v)).toEuclideanLin x)

def unload (x : Space ((window c).Out h)) : State q :=
  DiagramWindow.exit c le w fit hk ((signs (after c h v)).toEuclideanLin x)

theorem load_norm (x : Space ((window c).In h)) : ‖load c v le w fit hk x‖ = ‖x‖ := by
  unfold load DiagramWindow.entry
  rw [Antisym.sector_norm,norm_of_columns (source_columns c le),norm_of_columns (columns _)]

theorem unload_norm (x : Space ((window c).Out h)) : ‖unload c v le w fit hk x‖ = ‖x‖ := by
  unfold unload DiagramWindow.exit
  rw [Antisym.sector_norm,norm_of_columns (target_columns c le),norm_of_columns (columns _)]

set_option maxHeartbeats 800000 in
theorem physical {r l : Circuit q}
    (hr : Rounded fit w.size r (source a (count c)) (colLaunch (geometry c w) w.size (input_cap c w)))
    (hl : Rounded fit w.size l (source a (X := (window c).X) rfl)
      (rowLaunch (geometry c w) w.size (input_cap c w)))
    (x : Space ((window c).In h)) :
    dist (eval (circuit fit r l) (load c v le w fit hk x))
      (unload c v le w fit hk ((core c h v).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have e := placed_rounded c w hr hl le hk ((signs (before c h v)).toEuclideanLin x)
  rw [norm_of_columns (columns _),← apply_mul,pass,apply_mul] at e
  exact e

end Fourier.Staircase.Sweep.Marks
