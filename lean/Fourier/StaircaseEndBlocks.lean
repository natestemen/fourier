import Fourier.StaircaseEndParts
import Fourier.StaircaseEndFinal

/-!
# The six deterministic blocks of a profile pair

The first block of each pass finishes a change of encoding. The
entrance then splices and restores its two permutation registers.
The last block of each pass prints ordinary labels. All dependence
of the gate lists on the exterior tag is confined to these blocks.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Joint
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Sweep Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

variable {N p t b n h j k c u v : ℕ} {s : Orientation} {W : Tile n} {A : W.Shapes}
    {d : Orientation} {fit : n ≤ b} {large : b ≤ 2*N} {Y : W.place.Exit s}
    (I : Install (Budget.processor N p t b j k c h) h (spec W A d fit N p t))
    (T : Port.Lists.Format N p t b)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (law : Unsigned.Compiler c)

local notation "m" => Budget.extra N p t b c h
local notation "R" => spec W A d fit N p t
local notation "reg" => Budget.total N p t b j k c h

def fixed (large : b ≤ 2*N) : Fixed reg where
  expandOld := traversal I (ready_initial _ _) (Reserve.count W A d fit (ready_initial _ _))
    (Unsigned.query law large p t) (Budget.space R j k c h)
  expandNew := traversal I (Slice.Place.end_ready _ _) (Reserve.count W A d fit (Slice.Place.end_ready _ _))
    (Unsigned.query law large p t) (Budget.space R j k c h)
  radix := (Factor.pairWord W A d fit large
    ((signed_space ht).trans (inside N p b j k m)) K).gates
  sampleOld := Stream.lift (Formats.first large p ht k m) ((Reserve.enter W A d fit P).both fit K).gates
  sampleNew := Stream.lift (Formats.last large p ht k m) ((Reserve.leave W A d fit Q).both fit K).gates

variable (C : Formats W Y A d (W.roots Y) fit large p t k)
    (E : Formats.Streaming Y I T (Unsigned.budget c N p b))
    (norm : Port.Lists.Canonical T) (small : (W.meeting A d).cells ≤ bitReserve b)

def changes : Changes reg where
  beginOld := remainder E.entry (Formats.firstPerm (Y := Y) (A := A) (d := d) (fit := fit)) ++
    (C.route m ht).enter
  splice := (C.route m ht).relabel
  unpack := (C.route m ht).leave ++ Stream.lift (Formats.first large p ht k m)
    (Reserve.shuffle N p t b (Reserve.old W Y A d fit))
  endOld := Stream.lift (Formats.first large p ht k m)
      (reverse (Reserve.shuffle N p t b (Reserve.old W Y A d fit))) ++ C.printOld m ht
  beginNew := remainder E.exit (Reserve.new W Y A d fit) ++
    (show Circuit (Site.fullSize b (Profile.width N p b j k m)) from Wire.openTray (Formats.last large p ht k m)) ++
    Stream.lift (Formats.last large p ht k m) (Reserve.shuffle N p t b (Reserve.new W Y A d fit))
  endNew := Stream.lift (Formats.last large p ht k m)
      (reverse (Reserve.shuffle N p t b (Reserve.new W Y A d fit))) ++ C.printNew m ht

private theorem order_old {z : ℕ} (a b c d e f g h i j k : Circuit z) :
    (a ++ b) ++ ((((c ++ d ++ e ++ f ++ g) ++ (h ++ i ++ j)) ++ k)) =
    a ++ (b ++ c) ++ d ++ e ++ f ++ (g ++ h) ++ i ++ (j ++ k) := by simp only [List.append_assoc]

private theorem order_new {z : ℕ} (a b c d e f g : Circuit z) :
    (a ++ b) ++ ((c ++ (d ++ e ++ f)) ++ g) =
    a ++ (b ++ c ++ d) ++ e ++ (f ++ g) := by simp only [List.append_assoc]

private theorem route_aux {w : ℕ} {enough : Profile.Fits N p t b (tagWidth b) w}
    (Z : Factor.Route W Y A d fit large enough)
    (l : radixWidth N p t b ≤ Site.fullSize b w) :
    (Z.pulse K).gates =
      let F := (Factor.pairWord W A d fit large l K).gates
      Z.enter ++ F ++ Z.relabel ++ reverse F ++ Z.leave := by
  simp only [Factor.Route.pulse,gates_then,gates_undo,Pulse.gates_literal]

theorem route_parts : ((C.route m ht).pulse K).gates =
    let F := (Factor.pairWord W A d fit large ((signed_space ht).trans (inside N p b j k m)) K).gates
    (C.route m ht).enter ++ F ++ (C.route m ht).relabel ++ reverse F ++ (C.route m ht).leave :=
  route_aux K _ _

theorem sampler {q w : ℕ} (fit : n ≤ b) (π : Equiv.Perm (Fin q))
    (L : Layers W A d N p t b q) (l : Profile.space N p t b q (2*b) ≤ w) :
    ((Reserve.pulse fit K π L).room l).gates =
      Stream.lift l (Reserve.shuffle N p t b π) ++ Stream.lift l (L.both fit K).gates ++
      Stream.lift l (reverse (Reserve.shuffle N p t b π)) := by
  rw [lifted,Reserve.pulse,gates_then,gates_then,gates_undo,Pulse.gates_literal,lift_append,lift_append]

theorem lead_parts :
    (C.front m ht K P).gates =
    ((C.route m ht).enter ++ (Factor.pairWord W A d fit large
      ((signed_space ht).trans (inside N p b j k m)) K).gates ++ (C.route m ht).relabel ++
      reverse (Factor.pairWord W A d fit large
        ((signed_space ht).trans (inside N p b j k m)) K).gates ++ (C.route m ht).leave) ++
      (Stream.lift (Formats.first large p ht k m) (Reserve.shuffle N p t b (Reserve.old W Y A d fit)) ++
       Stream.lift (Formats.first large p ht k m) ((Reserve.enter W A d fit P).both fit K).gates ++
       Stream.lift (Formats.first large p ht k m)
         (reverse (Reserve.shuffle N p t b (Reserve.old W Y A d fit)))) ++ C.printOld m ht := by
  rw [Formats.front,gates_then,gates_then,Pulse.gates_literal,route_parts,Reserve.left,sampler]

private theorem fixed_old {w : ℕ} (a b c d e f g h i j k : Circuit w) :
    (Fixed.mk a b c d e).old (Changes.mk f g h i j k) = a ++ f ++ c ++ g ++ reverse c ++ h ++ d ++ i := rfl

theorem old_shape :
    (fixed I ht K P Q law large).old (changes I T ht C E) =
    traversal I (ready_initial _ _) (Reserve.count W A d fit (ready_initial _ _))
      (Unsigned.query law large p t) (Budget.space R j k c h) ++
    (remainder E.entry (Formats.firstPerm (Y := Y) (A := A) (d := d) (fit := fit)) ++
      (C.route m ht).enter) ++
    (Factor.pairWord W A d fit large ((signed_space ht).trans (inside N p b j k m)) K).gates ++
    (C.route m ht).relabel ++
    reverse (Factor.pairWord W A d fit large ((signed_space ht).trans (inside N p b j k m)) K).gates ++
    ((C.route m ht).leave ++ Stream.lift (Formats.first large p ht k m)
      (Reserve.shuffle N p t b (Reserve.old W Y A d fit))) ++
    Stream.lift (Formats.first large p ht k m) ((Reserve.enter W A d fit P).both fit K).gates ++
    (Stream.lift (Formats.first large p ht k m)
      (reverse (Reserve.shuffle N p t b (Reserve.old W Y A d fit))) ++ C.printOld m ht) := by
  rw [fixed,changes,fixed_old]

theorem old_eq :
    (C.stream ht K P Q I T (Unsigned.query law large p t) E norm small).old =
    (fixed I ht K P Q law large).old (changes I T ht C E) := by
  change E.entry.readout I (ready_initial _ _) (Reserve.count W A d fit (ready_initial _ _))
      (Unsigned.query law large p t) (Formats.firstPerm (Y := Y) (A := A) (d := d) (fit := fit)) ++
    (C.front m ht K P).gates = _
  rw [split_cache,lead_parts,old_shape]
  exact order_old _ _ _ _ _ _ _ _ _ _ _

theorem new_eq :
    (C.stream ht K P Q I T (Unsigned.query law large p t) E norm small).new =
    (fixed I ht K P Q law large).new (changes I T ht C E) := by
  simp only [Formats.stream,split_cache,Formats.back,gates_then,Pulse.gates_literal,
    gates_undo,lifted,Reserve.right,Reserve.pulse,lift_append,
    Fixed.new,fixed,changes]
  exact order_new _ _ _ _ _ _ _

end Fourier.Staircase.Profile.EdgeScan.Joint
