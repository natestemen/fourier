import Fourier.StaircaseSweepTracks
import Fourier.StaircaseSweepWiring
import Fourier.StaircaseSweepCode

/-!
# Interface between the ordinary cuts and the two content tapes

At the input the required information is the two old words and the
matching. No copy of the valley is needed. At the output the two tape
words determine the ordinary cut. These are coordinate identities on
all ordinary labels, independent of the signed-state theorem.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.Geometry.Inbound Contents Young Young.Cut.Panel Strip Peel

variable {n b N : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N) (p t : ℕ)

private theorem read_word {D : YoungDiagram} {d : Orientation}
    (cap : D.card ≤ b) (large : b ≤ 2*N) :
    Function.Injective (fun T : Fill D => Word.data d (2*b) (allocation N p t b).d b T) :=
  Word.data_inj (cap.trans (by omega)) cap
    ((show 2*b ≤ b+b+Nat.sqrt (2*b) by omega).trans_lt (Word.room large))

def inputTape (b N : ℕ) (x : W.Input Y) :=
  (Word.data (sign d false) (2*b) (allocation N p t b).d b
      (rowIndex (g := W.place.active Y) x (W.thin Y)),
    Word.data (sign d true) (2*b) (allocation N p t b).d b
      (colIndex (g := W.place.active Y) x (W.thin Y)),
    ticket (W.place.signs Y) x)

private theorem present (x : W.Input Y) :
    lookup (W.place.signs Y) x (chain x 0) (rowIndex (g := W.place.active Y) x (W.thin Y))
      (colIndex (g := W.place.active Y) x (W.thin Y)) (ticket (W.place.signs Y) x) ≠ 0 := by
  rw [Slice.own_lookup (W.place.signs Y) (W.thin Y) s (fun _ _ => rfl),if_pos rfl]
  exact one_ne_zero

include fit large in
theorem input_injective : Function.Injective (W.inputTape Y d p t b N) := by
  intro x y eq
  have l : (W.place.active Y).left.card ≤ b :=
    ((W.place.active Y).rank_mono (Nat.zero_le W.cols.size)).trans ((W.top_le Y).trans fit)
  have r : (W.place.active Y).right.card ≤ b :=
    ((rowRank_mono (W.place.active Y) (Nat.zero_le W.rows.size)).trans_eq
      (W.balance Y).symm).trans ((W.top_le Y).trans fit)
  rw [inputTape,inputTape,Prod.mk.injEq,Prod.mk.injEq] at eq
  have e := read_word p t (D := (W.place.active Y).left) l large eq.1
  have f := read_word p t (D := (W.place.active Y).right) r large eq.2.1
  refine Geometry.Cut.ext ?_ ?_
  · rw [← lookup_bits _ _ (W.present Y x),← lookup_bits _ _ (W.present Y y),eq.2.2]
  · rw [← lookup_shape _ _ (W.present Y x),← lookup_shape _ _ (W.present Y y),eq.2.2,e,f]

theorem reads_draw (b N : ℕ) (A : W.Shapes) (a : W.Draws Y A d) :
    W.inputTape Y d p t b N (W.wiring Y A d a) =
      (Word.data (sign d false) (2*b) (allocation N p t b).d b a.2.val.1,
       Word.data (sign d true) (2*b) (allocation N p t b).d b a.2.val.2.1,
       W.smallMask Y A d a) := by
  obtain ⟨l,r,m⟩ := W.small_labels Y A d a
  rw [inputTape,W.wiring_eq,l,r,m]
  rfl

def outputTape (b N : ℕ) (z : (W.place.active Y).Ends) (y : W.Output Y) :=
  (Word.data (sign d false) (2*b) (allocation N p t b).d b (W.printLabel Y z y).2.1,
   Word.data (sign d true) (2*b) (allocation N p t b).d b (W.printLabel Y z y).2.2)

theorem print_injective (z : (W.place.active Y).Ends) :
    Function.Injective (W.printLabel Y z) := by
  intro x y eq
  have h : endProfile (z,x) = endProfile (z,y) := by
    rw [(W.printLabel_at Y z x).2,(W.printLabel_at Y z y).2,eq]
  have e := end_orthonormal (z,x) (z,y)
  rw [h,end_orthonormal,if_pos rfl] at e
  exact of_not_not fun ne => one_ne_zero (e.trans (if_neg (fun q => ne (congrArg Prod.snd q))))

include fit large in
theorem output_injective (z : (W.place.active Y).Ends) :
    Function.Injective (W.outputTape Y d p t b N z) := by
  intro x y eq
  rw [outputTape,outputTape,Prod.mk.injEq] at eq
  have cap := (W.top_le Y).trans fit
  have act (u : Orientation) :
      Function.Injective (fun a : (Σ A : Shape (W.top Y), Tableau A) =>
        Word.data u (2*b) (allocation N p t b).d b a.2) :=
    Word.index_inj (cap.trans (by omega)) cap
      ((show 2*b ≤ b+b+Nat.sqrt (2*b) by omega).trans_lt (Word.room large))
  have i := act (sign d false)
    (a₁ := ⟨_,(W.printLabel Y z x).2.1⟩) (a₂ := ⟨_,(W.printLabel Y z y).2.1⟩) eq.1
  have j := act (sign d true)
    (a₁ := ⟨_,(W.printLabel Y z x).2.2⟩) (a₂ := ⟨_,(W.printLabel Y z y).2.2⟩) eq.2
  apply W.print_injective Y z
  generalize W.printLabel Y z x = l at *
  generalize W.printLabel Y z y = r at *
  obtain ⟨A,T,U⟩ := l
  obtain ⟨B,P,Q⟩ := r
  obtain rfl : A = B := congrArg Sigma.fst i
  exact congrArg (Sigma.mk A) (Prod.ext (eq_of_heq (Sigma.mk.inj i).2)
    (eq_of_heq (Sigma.mk.inj j).2))

end Fourier.Staircase.Sweep.Tile
