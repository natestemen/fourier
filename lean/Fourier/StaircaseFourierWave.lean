import Fourier.StaircaseFourierNorm
import Fourier.StaircaseSweepRegionCircuit

/-!
# One Hilbert space for all sizes, saved files, and spectators

A tag consists of the coherent size, arbitrary reference, and the
whole saved file. The physical cut at the pivot can depend on the tag.
Both regions are parameterized by the same original input.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT

abbrev Tag (b : ℕ) (R : Type) := Σ d : Fin (b+1), R × File d.val b
abbrev Source (b : ℕ) (R : Type) [Fintype R] := EuclideanSpace ℂ (Input b R)

variable {b q : ℕ} {R : Type} [Fintype R] {s : Orientation}

def reading (late : Bool) : Bands.Bank.Directions (Key b) :=
  if late then Cut.Axes.after else Cut.Axes.before

def savedAt (late : Bool) (x : Source b R) (z : Tag b R) :=
  loaded (reading late) z.2.2 (Chunks.sector x z.1 z.2.1)

def sortedAt (late : Bool) (x : Source b R) (z : Tag b R) :=
  let u := branch z.2.2
  Cut.input u.image u.domain (savedAt late x z)

theorem saved_ip (late : Bool) (x y : Source b R) :
    (∑ z : Tag b R, ip (savedAt late x z) (savedAt late y z)) = inner ℂ x y := by
  rw [Fintype.sum_sigma,PiLp.inner_apply,Fintype.sum_prod_type,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [Fintype.sum_prod_type,Finset.sum_comm (s := Finset.univ (α := GroupN d.val))]
  refine Finset.sum_congr rfl fun u _ => ?_
  apply (file_ip (reading late) (Chunks.sector x d u) (Chunks.sector y d u)).trans
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [RCLike.inner_apply,mul_comm]; rfl

theorem sorted_ip (late : Bool) (x y : Source b R) :
    (∑ z : Tag b R, ip (sortedAt late x z) (sortedAt late y z)) = inner ℂ x y := by
  simp only [sortedAt,input_ip,saved_ip]

def positionAt (late out : Bool) (z : Tag b R) : Chunks.Position z.1.val :=
  if late = out then
    if late then Chunks.exitPos z.1.val else ⟨_,_,Reachable.start z.1.val⟩
  else ⟨_,_,(branch z.2.2).reached⟩

abbrev Maps (b : ℕ) (R : Type) (s : Orientation) (q : ℕ) :=
  ∀ z : Tag b R, Sweep.TapeMap z.1.val s q

def field (E : Maps b R s q) (late out : Bool) (x : Source b R) (z : Tag b R) : State q :=
  (E z).placed (positionAt late out z).reach (sortedAt late x z)

theorem placed_ip {n : ℕ} (T : Sweep.TapeMap n s q) (P : Chunks.Position n)
    (v w : GroupN n → ℂ) :
    inner ℂ (T.placed P.reach v) (T.placed P.reach w) = ip v w := by
  rw [Sweep.TapeMap.placed,Sweep.TapeMap.placed,Sweep.TapeMap.atCut,Sweep.TapeMap.atCut,
    LinearIsometry.inner_map_map,PiLp.inner_apply]
  refine Eq.trans ?_ (anyCut_unitary s P.reach v w)
  exact Finset.sum_congr rfl fun _ _ => by rw [RCLike.inner_apply,mul_comm]

theorem field_ip (E : Maps b R s q) (late out : Bool) (x y : Source b R) :
    (∑ z, inner ℂ (field E late out x z) (field E late out y z)) = inner ℂ x y := by
  simp only [field,placed_ip,sorted_ip]

theorem at_pivot (E : Maps b R s q) (x : Source b R) (z : Tag b R) :
    field E true false x z =
      (E z).atCut (branch z.2.2).reached
        (exchange s z.2.2 ((branch z.2.2).left s (savedAt false x z))) := by
  unfold savedAt
  rw [show reading (b := b) false = Cut.Axes.before by rfl,exchanged]
  rfl

theorem pivot_out (E : Maps b R s q) (x : Source b R) (z : Tag b R) :
    field E false true x z =
      (E z).atCut (branch z.2.2).reached ((branch z.2.2).left s (savedAt false x z)) := rfl

end Fourier.Staircase.Transform
