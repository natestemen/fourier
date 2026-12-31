import Fourier.StaircaseActivePacket
import Fourier.StaircaseActiveRecover

/-!
# Recovering all three internal machine boundaries

Only the two exposed final frontiers and their common coefficient
description are required. The intermediate endpoints and the input
and output of the pending packet are consequences.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT

variable {ι : Type} [Fintype ι] {m c q d N p r u : ℕ}
    (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ)

def entry (N p r u : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q) (f : Data T) :=
  outerCode N p r u z (panels (incoming T)) (before (incoming T) f)

def exit (N p r u : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ) (f : Data T) :=
  outerCode N p r u z (panels (outgoing T))
    (before (outgoing T) (fun i => (T i).center b x (f i)))

structure Boundary (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ)
    (A Z : Point N (total N p r m u d c q)) where
  amplitudes : Logical N → Data T
  enter : ∀ ψ, A.view ψ = entry N p r u z T (amplitudes ψ)
  leave : ∀ ψ, Z.view ψ = exit N p r u z T b x (amplitudes ψ)

namespace Boundary
variable {z T b x} {A Z : Point N (total N p r m u d c q)}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)
    (I : Boundary z T b x A Z)

def first (pc : Machine.Config) :=
  recover K small pos ops z (panels (incoming T)) A
    (fun ψ => before (incoming T) (I.amplitudes ψ)) I.enter pc

def last (pc : Machine.Config) :=
  recover K small pos ops z (panels (outgoing T)) Z
    (fun ψ => before (outgoing T) (fun i => (T i).center b x (I.amplitudes ψ i))) I.leave pc

def middle (pc : Machine.Config) : Point N (total N p r m u d c q) :=
  ⟨pc,(eval (sign N p r m u d c q)).symm.toLinearIsometry.comp
    (I.last K small pos ops pc).view⟩

theorem first_view (pc : Machine.Config) (ψ : Logical N) :
    (I.first K small pos ops pc).view ψ = opened N p r u z T (I.amplitudes ψ) := rfl

theorem last_view (pc : Machine.Config) (ψ : Logical N) :
    (I.last K small pos ops pc).view ψ = centered N p r u z T b x (I.amplitudes ψ) := rfl

theorem middle_view (pc : Machine.Config) (ψ : Logical N) :
    (I.middle K small pos ops pc).view ψ = staged N p r u z T b x (I.amplitudes ψ) := by
  change (eval (sign N p r m u d c q)).symm (centered N p r u z T b x (I.amplitudes ψ)) = _
  rw [← sign_exact,LinearIsometryEquiv.symm_apply_apply]

theorem read (pc : Machine.Config) :
    (grid K small pos ops z (panels (incoming T))).Images (I.first K small pos ops pc) A :=
  images K small pos ops z (panels (incoming T)) A
    (fun ψ => before (incoming T) (I.amplitudes ψ)) I.enter pc

theorem emit (pc : Machine.Config) :
    (grid K small pos ops z (panels (outgoing T))).Images (I.last K small pos ops pc) Z :=
  images K small pos ops z (panels (outgoing T)) Z
    (fun ψ => before (outgoing T) (fun i => (T i).center b x (I.amplitudes ψ i))) I.leave pc

theorem exact (s t : Machine.Config) :
    (packet N p r u z T b x (fun _ _ => 0)).Images
      (I.middle K small pos ops s) (I.last K small pos ops t) :=
  fun ψ => ⟨packet N p r u z T b x (I.amplitudes ψ),rfl,
    (I.middle_view K small pos ops s ψ).trans (before_packet N p r u z T b x _).symm,
    (I.last_view K small pos ops t ψ).trans (after_packet N p r u z T b x _).symm⟩

end Boundary
end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
