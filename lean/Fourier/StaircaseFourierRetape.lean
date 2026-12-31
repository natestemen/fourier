import Fourier.StaircaseFourierInstrument

/-!
# Static placement into the routing bank

A placement specifies how a full logical payload is represented
during the public event schedule. It can use non-contiguous records
and additional blank wires. Every actual gate is checked against this
representation at each meeting, including return to the ordinary cut.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

namespace Timed
variable {m n b p k q : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)}
  {big : M ≤ b} {small : b ≤ m}

def liftTape (E : TapeMap n s k) (plug : Bits k ↪ Bits q) : TapeMap n s q where
  encode av := (E.encode av).trans plug

theorem encode_twice {ι : Type} [Fintype ι] (a : ι ↪ Bits k) (plug : Bits k ↪ Bits q)
    (v : EuclideanSpace ℂ ι) :
    Code.encode (a.trans plug) v = Code.encode plug (Code.encode a v) := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr v]
  simp only [map_sum,map_smul,Code.basis]
  rfl

theorem lift_placed (E : TapeMap n s k) (plug : Bits k ↪ Bits q) {a : Frontier}
    (av : Reachable n a ks) (v : GroupN n → ℂ) :
    (liftTape E plug).placed av v = Code.encode plug (E.placed av v) :=
  encode_twice (E.encode av) plug _

namespace Factory
variable {F : Factory m p b k}

def installed (m p k : ℕ) (s : Orientation) (fit : n ≤ b) (plug : Bits (payload b m p k) ↪ Bits q) :=
  liftTape (layout m p k s fit) plug

theorem relist {ds : List RectangleSchedule.Cell} {f : Frontier}
    (s : Orientation) (plug : Bits (payload b m p k) ↪ Bits q) (fit : n ≤ b)
    (av : Reachable n f ks) (fv : Reachable n f ds) (e : ks.Perm ds) (v : GroupN n → ℂ) :
    (installed m p k s fit plug).placed av v = (installed m p k s fit plug).placed fv v := by
  let E := layout m p k s fit
  have h := Mobile.relist E fv av e .skip
    (fun i => Adapter.same av fv e i fit (Nat.le_add_left _ _)) (anyCut s av v)
  rw [Sweep.relist av fv e v] at h
  rw [installed,lift_placed,lift_placed]
  exact congrArg (Code.encode plug) h

namespace Instrument
variable (I : F.Instrument s order A d fit)

/-- The scheduled word acts like the indicated five blocks on the
incoming states. No accuracy claim occurs in this predicate. -/
def Matches (plug : Bits (payload b m p k) ↪ Bits q) (gs : Circuit q) : Prop :=
  ∀ (av : Reachable n W.entry ks) (v : GroupN n → ℂ),
    W.AllLines A s d (anyCut s W.reach v) →
    let x := (layout m p k s fit).placed av v
    eval gs (Code.encode plug x) = Code.encode plug (eval I.word x)

theorem placed {plug : Bits (payload b m p k) ↪ Bits q} {gs : Circuit q}
    (matchup : I.Matches plug gs) (av : Reachable n W.entry ks)
    {v : GroupN n → ℂ} (ok : W.AllLines A s d (anyCut s W.reach v)) :
    let E := installed m p k s fit plug
    let u := W.meeting A d
    dist (eval gs (E.placed av v)) (E.placed W.finish v) ≤
      ((u.letters + u.cells : ℕ) : ℝ)*tol (localBits m p (slots m))*amplitudeNorm v := by
  dsimp only [installed]
  rw [lift_placed,lift_placed,matchup av v ok,(Code.encode plug).isometry.dist_eq]
  exact I.accurate av ok

end Instrument
end Factory
end Timed
end Fourier.Staircase.Transform
