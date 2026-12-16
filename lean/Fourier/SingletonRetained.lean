import Fourier.SingletonWindow

/-!
# Removing the flat positions from a physical line

The rank function need only grow by zero or one at each step. It
constructs the injection of active letters into public edge numbers.
No permutation, nonempty interval or selection oracle is assumed.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Young Strip Contents Young.StripSeed

variable {n k m j t : ℕ} {s : Orientation}

structure Retained (k m : ℕ) where
  p : ℕ → ℕ
  step : ∀ t < k, p t ≤ p (t+1) ∧ p (t+1) ≤ p t + 1
  fit : p k ≤ m

namespace Retained
variable (P : Retained k m)

theorem mono {a b : ℕ} (h : a ≤ b) (cap : b ≤ k) : P.p a ≤ P.p b := by
  induction b,h using Nat.le_induction with
  | base => exact le_rfl
  | succ b _ ih => exact (ih (by omega)).trans (P.step b cap).1

theorem bound {i : ℕ} (hi : i ≤ k) : P.p i ≤ m := (P.mono hi le_rfl).trans P.fit

def count := P.p k - P.p 0

def interval : Interval m P.count :=
  band (P.p 0) m P.count (by have := P.fit;have := P.bound (Nat.zero_le k);unfold count;omega)

theorem slot_val (i : Fin P.count) : (P.interval.slot i).val = P.p 0+i.val := rfl

theorem slot_bounds (i : Fin P.count) :
    P.p 0 ≤ (P.interval.slot i).val ∧ (P.interval.slot i).val < P.p k := by
  have h := i.isLt
  unfold count at h
  rw [P.slot_val]
  omega

theorem range_iff (i : Fin m) :
    i ∈ Set.range P.interval.slot ↔ P.p 0 ≤ i.val ∧ i.val < P.p k := by
  constructor
  · rintro ⟨u,rfl⟩;exact P.slot_bounds u
  · intro h
    refine ⟨⟨i.val - P.p 0,by unfold count;omega⟩,Fin.ext ?_⟩
    exact Nat.add_sub_of_le h.1

private theorem select_aux {r : ℕ} (a : P.p 0 ≤ r) (b : r < P.p k) :
    ∃ t : Fin k, P.p t.val = r ∧ P.p (t.val+1) = r+1 := by
  have pick (i : ℕ) (hi : i ≤ k) (h : r < P.p i) :
      ∃ t : Fin k, P.p t.val = r ∧ P.p (t.val+1) = r+1 := by
    induction i with
    | zero => omega
    | succ i ih =>
      by_cases lt : r < P.p i
      · exact ih (by omega) lt
      have := P.step i hi
      exact ⟨⟨i,hi⟩,by dsimp;omega,by dsimp;omega⟩
  exact pick k le_rfl b

def select (i : Fin P.count) : Fin k :=
  (P.select_aux (P.slot_bounds i).1 (P.slot_bounds i).2).choose

theorem at_select (i : Fin P.count) :
    P.p (P.select i).val = (P.interval.slot i).val ∧
    P.p ((P.select i).val+1) = (P.interval.slot i).val+1 :=
  (P.select_aux (P.slot_bounds i).1 (P.slot_bounds i).2).choose_spec

theorem injective : Function.Injective P.select := by
  intro i j h
  apply P.interval.inj
  exact Fin.ext ((P.at_select i).1.symm.trans ((congrArg (fun t : Fin k => P.p t.val) h).trans
    (P.at_select j).1))

theorem selected (i : Fin P.count) (t : Fin k) :
    P.p t.val ≤ (P.interval.slot i).val ∧ (P.interval.slot i).val < P.p (t.val+1) ↔
      t = P.select i := by
  obtain ⟨lo,hi⟩ := P.at_select i
  constructor
  · intro h
    rcases lt_trichotomy t.val (P.select i).val with lt|eq|gt
    · have : P.p (t.val+1) ≤ P.p (P.select i).val := P.mono lt (P.select i).isLt.le
      omega
    · exact Fin.ext eq
    · have : P.p ((P.select i).val+1) ≤ P.p t.val := P.mono gt t.isLt.le
      omega
  · rintro rfl;omega

end Retained

variable {μ : Shape m}

theorem path_card (T : Tableau μ) (h : t ≤ m) : (path T t).card = t := by
  rw [path_at T h]
  exact (Young.SignedInduction.take T h).1.property


namespace Slots

variable (U : Slots n k) (s : Orientation) (hj : j ≤ n) (g : GroupN k)

private theorem cast_image {M : ℕ} (e : M = n) (p : GroupN n) (i : ℕ) :
    image ((Equiv.cast (congrArg GroupN e)).symm p) i = image p i := by subst M; rfl

theorem local_name (i : Fin k) :
    image (U.rowBand s hj g).p (U.offset+i.val) = U.offset+(g i).val := by
  change image ((retype s hj).symm (U.perm g)) _ = _
  rw [retype,cast_image (total_rank s hj)]
  let A := band U.offset n k U.fit
  have eq : U.perm g (A.slot i) = A.slot (g i) :=
    Equiv.Perm.extendDomain_apply_image g (Equiv.ofInjective A.slot A.inj) i
  exact (image_at (U.perm g) (A.slot i)).trans (congrArg Fin.val eq)

end Slots

namespace Retained
variable (P : Retained k m) (U : Slots n k) (hj : j ≤ n) (g : GroupN k)
    {T : Tableau μ} {F : ℕ → YoungDiagram}

def Reads (P : Retained k m) (U : Slots n k) (j : ℕ) (F : ℕ → YoungDiagram)
    (T : Tableau μ) : Prop := ∀ t ≤ k, F (n-(U.offset+t)+j) = path T (P.p t)

theorem view (h : P.Reads U j F T) (t : ℕ) (ht : t ≤ k) :
    (U.rowBand s hj g).kernel.view F (n-(U.offset+t)+j) = path T (P.p t) := by
  rw [BandKernel.view,if_pos, h _ ht]
  simp only [RowBand.kernel,Slots.rowBand]
  omega

theorem read_card (h : P.Reads U j F T) (t : ℕ) (ht : t ≤ k) :
    ((U.rowBand s hj g).kernel.view F (n-(U.offset+t)+j)).card = P.p t := by
  rw [P.view U hj g h t ht,path_card _ (P.bound ht)]

theorem active (h : P.Reads U j F T) (i : Fin P.count) (t : Fin k) :
    (U.rowBand s hj g).activeAt ((U.rowBand s hj g).kernel.view F) (P.p 0+i.val)
      (U.offset+t.val) ↔ t = P.select i := by
  rw [← P.selected i t,RowBand.activeAt]
  rw [and_iff_right (show (U.rowBand s hj g).a ≤ U.offset+t.val from Nat.le_add_right _ _),
    and_iff_right (show U.offset+t.val < (U.rowBand s hj g).b from Nat.add_lt_add_left t.isLt _)]
  rw [Nat.add_assoc U.offset t.val 1]
  rw [P.read_card U hj g h t.val t.isLt.le,P.read_card U hj g h (t.val+1) t.isLt]
  rfl

theorem locate (h : P.Reads U j F T) (i : Fin P.count) :
    (U.rowBand s hj g).locate ((U.rowBand s hj g).kernel.view F) (P.p 0+i.val) =
      U.offset+(P.select i).val := by
  let B := U.rowBand s hj g
  have w : ∃ t, B.activeAt (B.kernel.view F) (P.p 0+i.val) t :=
    ⟨_,(P.active U hj g h i _).mpr rfl⟩
  rw [RowBand.locate,dif_pos w]
  have wh := w.choose_spec
  have lo : U.offset ≤ w.choose := wh.1
  have hi : w.choose < U.offset+k := wh.2.1
  let t : Fin k := ⟨w.choose-U.offset,by omega⟩
  have eq : U.offset+t.val = w.choose := Nat.add_sub_of_le lo
  rw [← eq] at wh ⊢
  rw [(P.active U hj g h i t).mp wh]

theorem letter (h : P.Reads U j F T) (i : Fin P.count) :
    (U.rowBand s hj g).letter ((U.rowBand s hj g).kernel.view F) (P.p 0+i.val) =
      eigen μ T (P.interval.slot i) := by
  have hi := (P.select i).isLt
  rw [RowBand.letter]
  simp only [P.locate U hj g h i,Nat.add_assoc U.offset (P.select i).val 1,
    P.view U hj g h _ hi.le,P.view U hj g h ((P.select i).val+1) hi,(P.at_select i).1,(P.at_select i).2,
    difference_eq (path_adds T (P.interval.slot i).isLt)]
  rfl

end Retained
end Fourier.RectangleSchedule.UnitGrid
