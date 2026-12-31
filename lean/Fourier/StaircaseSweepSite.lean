import Fourier.StaircaseSweepSigns

/-!
# A live cell as the orthogonal sum of its actual spectator sectors
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry DiagramWindow

structure Site (b : ℕ) where
  geom : Geometry
  rows : ℕ
  cols : ℕ
  signs : geom.Opposite rows cols
  src : Frontier
  dst : Frontier
  cell : Cell
  todo : List Cell
  ready : Ready rows cols src (cell::todo)
  step : Adjacent rows cell src dst
  cap : geom.rank cols ≤ b

variable {n b : ℕ} {s : Strip.Orientation}

def Tile.site (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Strip.Orientation)
    (fit : n ≤ b) {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready (W.runs A d false) (W.runs A d true) a (c::cs))
    (adj : Adjacent (W.runs A d false) c a f) : Site b :=
  ⟨W.bundle Y A d,_,_,W.mixed Y A d,a,f,c,cs,av,adj,(W.packed_le Y A d).trans fit⟩

namespace Site
variable (S : Site b)

abbrev Input := S.geom.Cut S.src (S.cell :: S.todo)
abbrev Output := S.geom.Cut S.dst S.todo
abbrev crossing := splits S.signs S.ready S.step
abbrev Tag := S.geom.ActiveSector S.src S.cell S.todo (vertex S.rows S.cell-1)
instance tags : Fintype S.Tag := sectorFintype S.signs S.ready S.step

abbrev Live := {z : S.Tag // Nonempty (physicalTile z).Source}

def start (x : S.Input → ℂ) (z : S.Tag) : Exterior.Space (physicalTile z).Source :=
  WithLp.toLp 2 (fun i => x (S.crossing.incoming ⟨z,i⟩))

def finish (y : S.Output → ℂ) (z : S.Tag) : Exterior.Space (physicalTile z).Target :=
  WithLp.toLp 2 (fun i => y (S.crossing.outgoing ⟨z,i⟩))

theorem section_eq (x : S.Input → ℂ) (z : S.Tag) :
    S.finish (S.crossing.layer x) z = (physicalTile z).compressed.toEuclideanLin (S.start x z) := by
  exact congrArg (WithLp.toLp 2) (funext fun i => S.crossing.layer_at x z i)

theorem start_mass (x : S.Input → ℂ) :
    (∑ z : S.Live, ‖S.start x z.val‖^2) = ∑ i, ‖x i‖^2 := by
  have e : (∑ z, ‖S.start x z‖^2) = ∑ i, ‖x i‖^2 := by
    letI : Fintype S.crossing.Sector := S.tags
    rw [← Equiv.sum_comp S.crossing.incoming (fun i => ‖x i‖^2)]
    rw [Fintype.sum_sigma]
    exact Finset.sum_congr rfl fun z _ => EuclideanSpace.norm_sq_eq _
  rw [← e]
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro z hz
  rw [EuclideanSpace.norm_sq_eq]
  exact Finset.sum_eq_zero (fun i _ => False.elim (hz ⟨⟨z,⟨i⟩⟩,rfl⟩))

theorem finish_mass (y : S.Output → ℂ) :
    (∑ z : S.Live, ‖S.finish y z.val‖^2) = ∑ i, ‖y i‖^2 := by
  have e : (∑ z, ‖S.finish y z‖^2) = ∑ i, ‖y i‖^2 := by
    letI : Fintype S.crossing.Sector := S.tags
    rw [← Equiv.sum_comp S.crossing.outgoing (fun i => ‖y i‖^2)]
    rw [Fintype.sum_sigma]
    exact Finset.sum_congr rfl fun z _ => EuclideanSpace.norm_sq_eq _
  rw [← e]
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro z hz
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_eq_zero
  intro i _
  have eq := congrArg (fun M => M i i) (physicalTile z).compressed_rows
  dsimp only at eq
  rw [Matrix.mul_apply,Matrix.one_apply_eq] at eq
  obtain ⟨a,_,_⟩ := Finset.exists_ne_zero_of_sum_ne_zero (eq.trans_ne one_ne_zero)
  exact False.elim (hz ⟨⟨z,⟨a⟩⟩,rfl⟩)

theorem layer_mass (x : S.Input → ℂ) :
    (∑ i, ‖S.crossing.layer x i‖^2) = ∑ i, ‖x i‖^2 := by
  rw [← S.finish_mass,← S.start_mass]
  exact Finset.sum_congr rfl fun z _ => by
    rw [S.section_eq,Exterior.norm_of_columns (physicalTile z.val).compressed_columns]

end Site
end Fourier.Staircase.Sweep
