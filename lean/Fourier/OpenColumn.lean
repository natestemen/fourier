import Fourier.ColumnSupport
import Fourier.StripReverse

/-!
# An open geometric column, including arbitrary incoming multiplicity

Undo the incoming strip on the unfrozen end of the column and insert
the physical row placements. Every outgoing sector carries the same
incoming vector, with its argument read from the actual tableau prefix.
There is no normalization hypothesis on that vector. In particular the
incoming space can be entangled with a spectator or empty of amplitude.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge
variable {g : Geometry} {r q j : ℕ} (x : g.ColumnStart r q j)

def liveShape : Shape x.live.card := ⟨x.live,rfl⟩

abbrev Corner := ColumnInput (x.oldShape 0) x.live.card

variable {x} (signs : g.Opposite r q) (hj : j < q) (Q : Tableau (x.oldShape r))
  (u : x.Corner)

def Loaded (x : g.ColumnStart r q j) (u : x.Corner) : Prop :=
  u.Separated ∧ u.mass =
    ∑ T : Tableau x.liveShape, conj (u.eval (g.sign (col j)) T) * u.eval (g.sign (col j)) T

theorem load (x : g.ColumnStart r q j) (h : j < q) (z : Tableau x.liveShape → ℂ) :
    ∃ u : x.Corner, x.Loaded u ∧ ∀ T, u.eval (g.sign (col j)) T = z T := by
  obtain ⟨u,sep,mass,ev⟩ := Cut.load_exists (A := x.oldShape 0) (D := x.liveShape)
    (s := g.sign (col j)) (x.start h) (x.liveLink h).1 z
  exact ⟨u,⟨sep,by simp_rw [ev]; exact mass⟩,ev⟩

def openInput :=
  ((x.path signs hj r le_rfl).input u).prepare (x.length_eq signs hj) (g.sign (col j)) Q

def openOutput : x.terminal → ℂ :=
  Cut.sweepAt (x.length_eq signs hj) (openInput signs hj Q u)

def openWave {B : Shape (x.count r)} (Y : Tableau B) :=
  let p := x.path signs hj r le_rfl
  p.emitted Y * u.eval (g.sign (col j)) (take Y p.grows).2

theorem open_mass (sep : u.Separated) :
    (∑ l, conj (openOutput signs hj Q u l) * openOutput signs hj Q u l) = u.mass := by
  unfold openOutput openInput
  rw [Cut.sweepAt_norm,ColumnInput.prepare_mass _ (RowPath.separated _ u sep),RowPath.mass]

variable {y : g.ColumnEnd r q j}

theorem live_eq (eq : Unchanged r (column r j) x y) :
    shapeAt eq (Nat.zero_le r) = x.liveShape := Subtype.ext eq.first.symm

theorem open_norm (loaded : x.Loaded u) (eq : Unchanged r (column r j) x y) :
    (∑ Y : Tableau (shapeAt eq le_rfl), if x.Reads y Y then
      conj (openWave signs hj u Y) * openWave signs hj u Y else 0) = u.mass := by
  let f := fun T : SignedInduction.Path x.live.card =>
    conj (u.eval (g.sign (col j)) T.2) * u.eval (g.sign (col j)) T.2
  have h := density_sum signs hj eq f le_rfl
  rw [live_eq eq] at h
  rw [loaded.2]
  refine Eq.trans ?_ h
  refine Finset.sum_congr rfl fun Y _ => ?_
  unfold density openWave
  split
  · simp only [map_mul,f]
    ring
  · rfl

def openData (loaded : x.Loaded u) : x.SectorData signs hj Q where
  out := openOutput signs hj Q u
  wave := fun Y => openWave signs hj u Y
  mass := u.mass
  total := open_mass signs hj Q u loaded.1
  coeff := by
    intro y eq B Y Z he
    have h := sweep signs hj eq u Q Y Z he
    unfold openOutput openInput openWave
    dsimp only at h ⊢
    rw [h]
    ring
  norm := fun eq => open_norm signs hj u loaded eq

theorem open_expansion (loaded : x.Loaded u) {B : Shape (x.count r)} (Y Z : Tableau B) :
    openOutput signs hj Q u ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ∑ y : g.ColumnEnd r q j,
          (if x.Reads y Y then openWave signs hj u Y else 0) *
            columnMap signs hj (Pi.single x 1) y :=
  (openData signs hj Q u loaded).expansion Y Z

/-- The prefix on an allowed output has the prescribed incoming
shape. In particular a choice of isometric lift cannot change the
result of the sweep. -/
theorem Reads.origin {B : Shape (x.count r)} {Y : Tableau B}
    (h : x.Reads y Y) (eq : Unchanged r (column r j) x y) :
    (take Y (x.path signs hj r le_rfl).grows).1 = x.liveShape :=
  Subtype.ext ((h 0 (Nat.zero_le r)).trans eq.first.symm)

theorem open_expr (loaded : x.Loaded u) (z : SignedInduction.Path x.live.card → ℂ)
    (eval : ∀ T : Tableau x.liveShape, u.eval (g.sign (col j)) T = z ⟨_,T⟩)
    {B : Shape (x.count r)} (Y Z : Tableau B) :
    let p := x.path signs hj r le_rfl
    openOutput signs hj Q u ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ((∑ y : g.ColumnEnd r q j,
          (if x.Reads y Y then p.emitted Y else 0) *
            columnMap signs hj (Pi.single x 1) y) * z (take Y p.grows)) := by
  dsimp only
  rw [open_expansion signs hj Q u loaded,Finset.sum_mul]
  refine congrArg (_ * ·) (Finset.sum_congr rfl fun y _ => ?_)
  by_cases nz : columnMap signs hj (Pi.single x 1) y = 0
  · simp [nz]
  by_cases h : x.Reads y Y
  · have he (t : SignedInduction.Path x.live.card) (ht : t.1 = x.liveShape) :
        u.eval (g.sign (col j)) t.2 = z t := by
      obtain ⟨D,T⟩ := t
      change D = x.liveShape at ht
      subst D
      exact eval T
    simp only [if_pos h,openWave,he _ (h.origin signs hj (column_support signs hj nz))]
    ring
  · simp [h]

end Fourier.RectangleSchedule.Geometry.ColumnStart
