import Fourier.StaircaseExchangeTick
import Fourier.StaircaseExchangeOpen

/-!
# One register for a coherent family of varying cuts

The index may hold both endpoint registers, shape controls and any
spectator data. Each fiber has its own cut and its own live sectors.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Staircase.Cauchy

variable {ι : Type} [Fintype ι] {n m t N p r : ℕ}

abbrev Family (U : ι → Frame) := ∀ i, (U i).Data
abbrev Labels (U : ι → Frame) := Σ i, (U i).Key
abbrev Layout (U : ι → Frame) (n : ℕ) := Labels U ↪ Bits n

variable {U V : ι → Frame}

def code (E : Layout U n) (x : Family U) : State n :=
  Code.encode E (WithLp.toLp 2 (fun z => x z.1 z.2))

theorem measure (E : Layout U n) (x : Family U) :
    ‖code E x‖^2 = ∑ i, (U i).mass (x i) := by
  rw [code,LinearIsometry.norm_map,EuclideanSpace.norm_sq_eq,Fintype.sum_sigma]
  rfl

theorem norm_of_sq {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (e : a^2 = b^2) : a = b := by
  apply_fun Real.sqrt at e
  rwa [Real.sqrt_sq ha,Real.sqrt_sq hb] at e

abbrev Row (m : ℕ) (U V : ι → Frame) := ∀ i, Tick m (U i) (V i)

namespace Row
variable (T : Row m U V) (small : m ≤ 2*N) (p r : ℕ)

abbrev Sector := Σ i, (T i).Sector

def step (x : Family U) : Family V := fun i => (T i).step (x i)

theorem preserve (E : Layout U n) (F : Layout V n) (x : Family U) :
    ‖code F (T.step x)‖ = ‖code E x‖ := by
  apply norm_of_sq (norm_nonneg _) (norm_nonneg _)
  rw [measure,measure]
  exact Finset.sum_congr rfl (fun i _ => (T i).preserve _)

def input (x : Family U) (i : T.Sector) := (T i.1).enter small p r (x i.1) i.2
def output (y : Family V) (i : T.Sector) := (T i.1).leave small p r (y i.1) i.2

theorem first_mass (tag : T.Sector ↪ Bits t) (E : Layout U n) (x : Family U) :
    ‖Hardware.pack tag (T.input small p r x)‖ = ‖code E x‖ := by
  apply norm_of_sq (norm_nonneg _) (norm_nonneg _)
  rw [Hardware.pack,Control.norm_sum,measure,Fintype.sum_sigma]
  exact Finset.sum_congr rfl fun i _ => (T i).mass small p r (x i)

end Row
end Fourier.Staircase.Exchange.OpenRun
