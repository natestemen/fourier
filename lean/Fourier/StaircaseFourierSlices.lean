import Fourier.StaircaseFourierRetape

/-!
# Checking a decomposed public word one meeting at a time

An idle suffix only has to be idle on the final ideal states. No
assumption describes the action of an entire nonempty region. The
hybrid argument keeps the same signed input on every cut.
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

namespace Factory
variable {F : Factory m p b k} {R : Sweep.Partition n} {B : Shapes R}
    {plug : Bits (payload b m p k) ↪ Bits q}
    {a f : Frontier} {ds xs : List RectangleSchedule.Cell} {P : Plan R f ds a xs}

inductive Slices (F : Factory m p b k) (B : Shapes R) (s d : Orientation) (fit : n ≤ b)
    (plug : Bits (payload b m p k) ↪ Bits q) :
    {a : Frontier} → {xs : List RectangleSchedule.Cell} →
      Plan R f ds a xs → Circuit q → Prop where
  | done {ks : List RectangleSchedule.Cell} {e : ks.Perm ds} {gs : Circuit q}
      (idle : ∀ (av : Reachable n f ks) (v : GroupN n → ℂ), WordSigned B d v →
        let x := (installed m p k s fit plug).placed av v
        eval gs x = x) :
      Slices F B s d fit plug (.done e) gs
  | step {ks : List RectangleSchedule.Cell} {W : Tile n} {x : R.has false W.rows}
      {y : R.has true W.cols} {busy : W.cells ≠ []}
      {order : ks.Perm (W.cells ++ W.rest)} {tail : Plan R f ds W.exit W.rest}
      {gs hs : Circuit q} (I : F.Instrument s order (pairShapes B W x y) d fit)
      (first : I.Matches plug gs) (rest : Slices F B s d fit plug tail hs) :
      Slices F B s d fit plug (.next W x y busy order tail) (gs++hs)

set_option maxHeartbeats 600000 in
theorem Slices.close {gs : Circuit q} (run : F.Slices B s d fit plug P gs)
    (av : Reachable n a xs) (fv : Reachable n f ds)
    {v : GroupN n → ℂ} (signed : WordSigned B d v) :
    let E := installed m p k s fit plug
    dist (eval gs (E.placed av v)) (E.placed fv v) ≤
      (Mobile.slots (P.ledger B d):ℝ)*tol (localBits m p (slots m))*amplitudeNorm v := by
  dsimp only
  induction run with
  | @done ks e gs idle =>
    rw [idle av v signed,relist s plug fit av fv e v,dist_self]
    exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)) (Real.sqrt_nonneg _)
  | @step ks W x y busy order tail gs hs I first _ ih =>
    let E := installed m p k s fit plug
    let u := W.meeting (pairShapes B W x y) d
    have h := I.placed first av (lines_of_signed B W x y signed)
    have eq : Mobile.slots (u::tail.ledger B d) =
        u.letters + u.cells + Mobile.slots (tail.ledger B d) := rfl
    rw [eval_append,Plan.ledger,eq,Nat.cast_add,add_mul,add_mul]
    refine (dist_triangle _ (eval hs (E.placed W.finish v)) _).trans
      (add_le_add ?_ (ih W.finish))
    rw [(eval hs).isometry.dist_eq]
    exact h

end Factory

variable {R : Type} {F : Factory m p b k}
    {plug : Tag b R → Bits (payload b m p k) ↪ Bits q}

def maps (s : Orientation) (plug : Tag b R → Bits (payload b m p k) ↪ Bits q) :
    Maps b R s q :=
  fun z => Factory.installed m p k s (Nat.le_of_lt_succ z.1.isLt) (plug z)

def Checks (F : Factory m p b k) (s : Orientation) (late : Bool)
    (plug : Tag b R → Bits (payload b m p k) ↪ Bits q)
    (z : Tag b R) (h : Complete z.2.2) (gs : Circuit q) : Prop :=
  let D := layoutAt F.big z h
  F.Slices D.label s (direction late) D.fit (plug z) (route F.big late z h) gs

theorem Checks.pointwise {late : Bool} {z : Tag b R} {h : Complete z.2.2} {gs : Circuit q}
    (run : Checks F s late plug z h gs) :
    Pointwise (maps s plug) F.big late m p z h gs := by
  intro v signed
  have ok := Factory.Slices.close run (positionAt late false z).reach
    (positionAt late true z).reach signed
  rw [route_ledger] at ok
  exact ok

end Timed
end Fourier.Staircase.Transform
