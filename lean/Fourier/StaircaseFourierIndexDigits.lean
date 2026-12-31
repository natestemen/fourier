import Fourier.StaircaseFourierIndexChange

/-!
# Actual factorial digits in the extraction preparation

The label for each physical column includes the spectator and the
size of the selected band. Regardless of size the whole preparation
is charged once, with one operator-error slot.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}
namespace Family
variable {F : Family ι u} {n d : ℕ}

def accuracy (m p : ℕ) := localBits m p (slots m)
abbrev scratch (m p u d : ℕ) := Digit.scratch d (Digit.precision u (accuracy m p))
abbrev wires (m p n d u : ℕ) := n + scratch m p u d + 1

structure Digits (F : Family ι u) (m p n d : ℕ) where
  bank : Digit.Bank n d u
  seed : F.Raw → Bits n
  zero : ∀ i, bank.Zero (seed i)
  size : ∀ i, bank.size (seed i) = F.size i.1
  base : F.Raw ↪ Bits (wires m p n d u)
  groups : F.Groups ↪ Bits (wires m p n d u)
  base_at : ∀ i, Routing.ket (base i) = Digit.ket (scratch m p u d) (seed i) false
  group_at : ∀ (i : F.Raw) g, Routing.ket (groups ⟨i.1,i.2.1,i.2.2,g⟩) =
    Digit.ket (scratch m p u d) (bank.encodeAt (seed i) (size i) g) false

namespace Digits
variable (L : Digits F m p n d) (V : F.Wave m)

def initial := (Code.encode L.base).comp V.base
def ready := (Code.encode L.groups).comp V.prepared
def action := (Code.encode L.groups).comp V.acted

omit [Fintype ι] in
theorem column (i : F.Raw) :
    L.bank.exactPrepare (accuracy m p) (Routing.ket (L.base i)) =
      ∑ g : GroupN (F.size i.1), flat (F.size i.1) •
        Routing.ket (L.groups ⟨i.1,i.2.1,i.2.2,g⟩) := by
  erw [L.base_at i,L.bank.at_column _ _ _ (L.zero i) (L.size i)]
  exact Finset.sum_congr rfl fun g _ => congrArg (flat _ • ·) (L.group_at i g).symm

theorem exact_run (x : Logical m) :
    L.bank.exactPrepare (accuracy m p) (L.initial V x) = L.ready V x := by
  change L.bank.exactPrepare (accuracy m p) (Code.encode L.base (V.base x)) =
    Code.encode L.groups (V.prepared x)
  rw [encoded,encoded,map_sum,Fintype.sum_sigma,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [map_smul,L.column,Finset.smul_sum]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [smul_smul,mul_comm]
  rfl

variable (K : Synthesis.Routine)

private theorem estimate {g : Circuit q} {U : Rotation.Unitary q} {a b : Image m q}
    {ε : ℝ} (h : ‖Rotation.op (eval g) - Rotation.op U‖ ≤ ε)
    (ok : ∀ x, U (a x) = b x) (x : Logical m) :
    dist (eval g (a x)) (b x) ≤ ε*‖x‖ := by
  have t := ContinuousLinearMap.le_of_opNorm_le _ h (a x)
  rw [a.norm_map] at t
  rw [dist_eq_norm,← ok x]
  exact t

def slot : Slot (L.initial V) (L.ready V) where
  word := L.bank.prepare K (accuracy m p)
  error := tol (accuracy m p)
  nonneg := tol_nonneg _
  clean := estimate (L.bank.prepare_certified K (accuracy m p)).error (L.exact_run V)

def bill (K : Synthesis.Routine) (d u m p : ℕ) := Digit.Bank.bill K d u (accuracy m p)

def block : Transform.Block p (L.initial V) (L.ready V) [] (bill K d u m p) 1 :=
  (Transform.Block.piece p (L.slot V K) 1 (by simp [slot,accuracy])).limit (.refl _)
    (L.bank.prepare_certified K (accuracy m p)).price le_rfl

end Digits
end Family
end Fourier.Staircase.Transform.Index
