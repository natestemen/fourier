import Fourier.GridCapacity

/-!
# A finite plan for every occupied physical split

The witness is a real incoming tile label. This avoids imposing any
size requirement on impossible spectator records. The two orientation
gauges use identical numerical ranges, including the zero-degree case.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge DiagramWindow Layout
variable {g : Geometry} {r q n b : ℕ} {a f : Frontier} {c : Cell} {cs : List Cell}

abbrev OccupiedTile (g : Geometry) (r : ℕ) (a : Frontier) (c : Cell) (cs : List Cell) :=
  Σ z : g.ActiveSector a c cs (vertex r c-1), (physicalTile z).Source

variable (opp : g.Opposite r q) (av : Ready r q a (c::cs))
    (adj : Adjacent r c a f) (z : g.OccupiedTile r a c cs)

include opp av adj in
theorem occupied_size (i : ℕ) (hi : i ≠ vertex r c-1+1) :
    (z.1.val.shape i).card ≤ g.rank q := by
  let x := before (av.swapAt adj) (opp _ av.fresh.1 _ av.fresh.2.1) av.fresh.2.2 z.1 z.2
  have e : x.shape i = z.1.val.shape i := Function.update_of_ne hi _ _
  rw [← e]
  exact x.rank_bound av i

include opp av adj in
theorem sector_bounds (cap : g.rank q ≤ b) :
    (orient (g.sign (col c.2)) (z.1.val.shape (vertex r c-1))).card ≤ b ∧
    (orient (g.sign (col c.2)) (z.1.val.shape (vertex r c-1+2))).card ≤ b := by
  rw [orient_card,orient_card]
  exact ⟨(occupied_size opp av adj z _ (by omega)).trans cap,
    (occupied_size opp av adj z _ (by omega)).trans cap⟩

include opp av adj in
theorem sector_matrix (cap : g.rank q ≤ b) (size : b ≤ 2*n) (p t : ℕ) :
    let d := window z.1.property
    let e := windowNodes z.1.property
    let w := windowWeights z.1.property
    ∃ S : Fmm.Strict (gridPlan n p t b) d.X d.Y,
      d.particle.submatrix (d.splitRows e) (d.splitCols e w) =
        Matrix.fromBlocks (1 : Matrix d.Forced d.Forced ℂ) 0 0 S.geom.matrix := by
  have bounds := sector_bounds opp av adj z cap
  exact ⟨gridStrict z.1.property bounds.1 bounds.2 size p t,
    grid_blocks z.1.property bounds.1 bounds.2 size p t⟩

end Fourier.RectangleSchedule.Geometry

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry DiagramWindow

variable {d n b : ℕ} {s : Strip.Orientation} (W : Window d b) (Y : W.place.Exit s)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (sch : Layout.Schedule b) (hc : W.file (W.key true) = some zC)

include sch hc in
theorem occupied_matrix {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready (W.runs false) (W.runs true) a (c::cs))
    (adj : Adjacent (W.runs false) c a f)
    (z : (W.contracted Y zR zC).OccupiedTile (W.runs false) a c cs)
    (small : d ≤ b) (size : b ≤ 2*n) (p t : ℕ) :
    let D := window z.1.property
    let e := windowNodes z.1.property
    let w := windowWeights z.1.property
    ∃ S : Fmm.Strict (gridPlan n p t b) D.X D.Y,
      D.particle.submatrix (D.splitRows e) (D.splitCols e w) =
        Matrix.fromBlocks (1 : Matrix D.Forced D.Forced ℂ) 0 0 S.geom.matrix :=
  sector_matrix (W.contracted_signs Y zR zC) av adj z
    ((W.contracted_top Y zR zC sch hc).trans_le ((W.top_bound Y).trans small)) size p t

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
