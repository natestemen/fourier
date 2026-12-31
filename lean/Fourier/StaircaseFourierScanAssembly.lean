import Fourier.StaircaseFourierScanPrice

/-!
# Generating a word with a checked decomposition into signed meetings

The derivation keeps the actual instruction list. It can be compared
directly with the list produced by a public routing tree on a file.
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

open Profile.EdgeScan
variable {c l u v z H J : ℕ}

structure Primitives (m p b r c l u v : ℕ) where
  lhs : Words m p (slots m) b (Profile.tagWidth b) u
  rhs : Words m p (slots m) b (storeSize b) v
  law : Unsigned.Compiler c
  sort : Group.Compiler l
  le : Group.cost l m b ≤ r

structure Pins (k q : ℕ) (plug : Bits k ↪ Bits q) where
  select : Fin k ↪ Fin q
  read : ∀ x, plug x ∘ select = x
  same : ∀ x y, SameOutside select (plug x) (plug y)

variable {R : Sweep.Partition n} {a f : Frontier} {ds xs : List RectangleSchedule.Cell}

theorem assemble (F : Factory m p b k) (B : Shapes R) (P : Plan R f ds a xs)
    {plug : Bits (payload b m p k) ↪ Bits q} (pins : Pins _ _ plug) (charge : Meeting → ℕ)
    (step : ∀ {ks : List RectangleSchedule.Cell} (W : Tile n)
      (order : ks.Perm (W.cells ++ W.rest)) (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      W.meeting A d ∈ P.ledger B d → ∃ I : F.Instrument s order A d fit,
        I.word.length ≤ charge (W.meeting A d)) :
    ∃ U : Circuit q, U.length ≤ ((P.ledger B d).map charge).sum ∧ F.Slices B s d fit plug P U := by
  induction P with
  | done e => exact ⟨[],le_rfl,.done (fun _ _ _ => rfl)⟩
  | @next ks W x y busy order tail ih =>
    obtain ⟨I,cost⟩ := step W order x y (by rw [Plan.ledger];exact List.mem_cons_self)
    obtain ⟨V,price,check⟩ := ih (by
      intro ks' W' order' a b _ h
      exact step W' order' a b (by rw [Plan.ledger];exact List.mem_cons_of_mem _ h))
    refine ⟨place pins.select I.word ++ V,?_,.step I
      (I.fitted pins.select pins.read pins.same rfl) check⟩
    rw [List.length_append,place_length,Plan.ledger,List.map_cons,List.sum_cons]
    exact Nat.add_le_add cost price

variable (F : Factory m p b (scanExtra m p b r c)) (lib : Primitives m p b r c l u v)

def Materials (s : Orientation) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (space : (W.meeting A d).cells ≤ bitReserve b) (z : ℕ) : Prop :=
  Profile.EdgeScan.Region.Data W s A d fit F.pos F.large (le_refl ((m+1)^4))
    (format F.small p) (format_valid F.small p) F.ops space lib.sort lib.le c z

theorem charged (order : ks.Perm (W.cells ++ W.rest)) (scratch : r ≤ H*storage m p b)
    (control : z ≤ J*storage m p b) (supply : Materials F lib s A d fit space z) :
    ∃ I : F.Instrument s order A d fit,
      I.word.length ≤ invoice F.K m p b (Adapter.rate 4) (fixedRate H J c)
        (Budget.rate F.K 4 u v c) (W.meeting A d) := by
  obtain ⟨I,h⟩ := scanner F order lib.lhs lib.rhs lib.law supply
  exact ⟨I,h.trans (Nat.add_le_add_right (Nat.add_le_add_right (setup F scratch control) _) _)⟩

end Fourier.Staircase.Transform.Timed.Factory
