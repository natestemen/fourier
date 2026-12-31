import Fourier.StaircaseFourierResidentCost
import Fourier.StaircaseFourierAddress

/-!
# From a legal time tree to one coherent Fourier region

The routing labels contain the immutable addressing bits, including
the saved file. A branch may arrange the records in a different order
on entry. The common processor and the control history have explicit
wire locations throughout both regions.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT Routing.Resident

variable {n m p b a r w D C u k e : ℕ} {R : Type} [Fintype R] {s : Orientation}
    {E : Maps b R s (a*r+w)} {big : M ≤ b} {late : Bool}

abbrev bank (n a r w D C u : ℕ) := n+Routing.tape u D C+a*r+w
abbrev labelsAt (b : ℕ) (R : Type) (n : ℕ) := Tag b R ↪ Bits n

variable (x : labelsAt b R n) (φ : Tag b R → Equiv.Perm (Fin a))

def physical (r w D C u : ℕ) : Address b R (a*r+w) (bank n a r w D C u) :=
  Routing.Resident.address x φ (Routing.tape u D C) r w

theorem physical_single (z : Tag b R) (v : State (a*r+w)) (D C u : ℕ) :
    single (physical x φ r w D C u) z v =
      Routing.Resident.store (Routing.tape u D C) r w (x z) (φ z) v := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr v]
  let ins : State (a*r+w) →ₗ[ℂ] Bundle b R (a*r+w) := {
    toFun := fun u => (PiLp.single 2 z u : Bundle b R (a*r+w))
    map_add' := fun _ _ => PiLp.single_add (β := fun _ : Tag b R => State (a*r+w)) 2 z
    map_smul' := fun c a => by
      ext i
      by_cases hi : i = z <;> simp [hi] }
  change store (physical x φ r w D C u) (ins _) = _
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  let A := physical x φ r w D C u
  have h : WithLp.toLp 2 (fun j : Tag b R × Bits (a*r+w) =>
      (ins (Routing.ket i)).ofLp j.1 j.2) =
      EuclideanSpace.basisFun _ ℂ (z,i) := by
    ext j
    obtain ⟨y,t⟩ := j
    by_cases hy : y = z
    · subst y
      simp [ins,Routing.ket,EuclideanSpace.basisFun_apply]
    · simp [ins,Routing.ket,EuclideanSpace.basisFun_apply,hy]
  change Code.encode A (WithLp.toLp 2 (fun j => (ins (Routing.ket i)).ofLp j.1 j.2)) =
    Code.encode _ _
  rw [h,Code.basis,Code.basis]
  rfl

variable (S : Routing.Resident.Schedule n a r w D C u k e)
  (words : Tag b R → Circuit (a*r+w))

def Routed (E : Maps b R s (a*r+w)) (big : M ≤ b) (late : Bool)
    (x : labelsAt b R n) (φ : Tag b R → Equiv.Perm (Fin a))
    (S : Routing.Resident.Schedule n a r w D C u k e)
    (words : Tag b R → Circuit (a*r+w)) : Prop :=
  ∀ z : Tag b R, ∀ h : Sweep.Complete z.2.2,
    ∃ gs, S.Valid (x z) (φ z) gs ∧
      ∀ v, Sweep.WordSigned (layoutAt big z h).label (direction late) v →
        let y := (E z).placed (positionAt late false z).reach v
        eval gs y = eval (words z) y

def routedRegion (ok : ∀ z h, Pointwise E big late m p z h (words z))
    (tree : Routed E big late x φ S words) :
    Region (physical x φ r w D C u) E big late m p where
  word := S.program
  blocks := words
  local_ok := ok
  run := by
    intro z h v signed
    obtain ⟨gs,valid,agree⟩ := tree z h
    simp only [physical_single,S.execute valid,agree v signed]

end Fourier.Staircase.Transform
