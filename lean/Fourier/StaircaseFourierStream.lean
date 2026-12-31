import Fourier.StaircaseFourierAlign

/-!
# Transfer the checked meetings to the common instruction tree

The schedule condition can be checked on a single gate or an idle
string at a time. No inner product, amplitude bound, or signed space
appears in this condition.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform.Timed.Factory
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {m n b p k q r base per : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)} {F : Factory m p b k}
  {space : (W.meeting A d).cells ≤ bitReserve b}

variable {P : Sweep.Partition n} {B : Shapes P}
    {plug : Bits (payload b m p k) ↪ Bits q}
    {a f : Frontier} {ds xs : List RectangleSchedule.Cell} {plan : Plan P f ds a xs}
    {us : Circuit (payload b m p k)} {gs : Circuit q}

theorem Slices.transfer
    (localRun : F.Slices B s d fit (Function.Embedding.refl _) plan us)
    (aligned : Align plug us gs) : F.Slices B s d fit plug plan gs := by
  induction localRun generalizing gs with
  | @done ks e tail idle =>
    refine .done ?_
    intro av v signed
    have eq := idle av v signed
    simp only [installed,lift_placed,encode_refl] at eq
    simp only [installed,lift_placed,aligned.implements.on_state,eq]
  | @step ks W x y busy order tail first rest I act _ ih =>
    obtain ⟨U,V,rfl,step,more⟩ := aligned.split
    refine .step I ?_ (ih more)
    intro av v signed
    have eq := act av v signed
    simp only [encode_refl] at eq
    dsimp only
    rw [step.on_state,eq]

variable {R : Type} {late : Bool} {n a r w D C u v e H J L G T : ℕ}
  {X : Frame R b m p k n a r w}

abbrev Local (F : Factory m p b k) (R : Type) (s : Orientation) (late : Bool) (T : ℕ) :=
  ListsReady F s late (fun _ : Tag b R => Function.Embedding.refl _) T

def Compatible (X : Frame R b m p k n a r w)
    (tree : Routing.Resident.Schedule n a r w D C u v e)
    (words : Tag b R → Circuit (payload b m p k)) : Prop :=
  ∀ y : Tag b R, Complete y.2.2 → ∃ events, Routing.Legal (X.x y) tree.ts events ∧
    Align (X.plug y) (words y) (Routing.Resident.direct tree.instructions (X.order y) events)

def dispatch (tree : Routing.Resident.Schedule n a r w D C u v e)
    (limits : PlanLimits b m p (n-X.kept) a r w D u v e H J L)
    (price : tree.Priced (G*Mobile.step m p b))
    {words : Tag b R → Circuit (payload b m p k)}
    (pieces : ∀ y : Tag b R, ∀ h, Checks F s late (fun _ => Function.Embedding.refl _) y h (words y))
    (schedule : Compatible X tree words) :
    Dispatch F X s late D C u v e H J L G where
  tree := tree
  limits := limits
  price := price
  pieces y h := by
    obtain ⟨es,law,aligned⟩ := schedule y h
    exact ⟨es,law,Slices.transfer (pieces y h) aligned⟩

theorem available {c l i j z : ℕ}
    (F : Factory m p b (scanExtra m p b r c)) (lib : Primitives m p b r c l i j)
    (scratch : r ≤ H*storage m p b) (control : z ≤ J*storage m p b)
    (data : ∀ y : Tag b R, ∀ h, ScanData F lib s late y h z) :
    Local F R s late (F.amount H J i j c) := by
  refine files F lib scratch control _ ?_ data
  intro y h
  refine ⟨Function.Embedding.refl _,fun _ => rfl,?_⟩
  intro x y i out
  exact False.elim (out ⟨i,rfl⟩)

end Fourier.Staircase.Transform.Timed.Factory
