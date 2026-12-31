import Fourier.StaircaseMeetingInterior

/-!
# Address updates from local tableau formats

The four conversions below see only the local matching and the
translated list of path changes, with the exterior data as a read-only
parameter. Their output never needs to rebuild an exterior path.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Exchange.OpenRun.Padding.Active

variable {n b N p t k u v : ℕ} {s d : Orientation} {W : Tile n}

structure Payload (W : Tile n) (s d : Orientation) (N p t b u v : ℕ) : Prop where
  firstForward : CanWrite u v (marked W (s := s) Sigma.fst b (early W b))
    (lowData W d N p t b)
  firstBack : CanWrite u v (marked W (s := s) Sigma.fst b (lowData W d N p t b))
    (early W b)
  lastForward : CanWrite u v (marked W (s := s) Sigma.fst b (late W b))
    (highData W d N p t b)
  lastBack : CanWrite u v (marked W (s := s) Sigma.fst b (highData W d N p t b))
    (late W b)

private theorem forward {α : Type} {q r : ℕ} {f : α → W.Segment s} {x y : α → Bits (Position.cutBits b)}
    {data : α → Bits q} (width : Position.cutBits b ≤ u)
    (tagged : CanWrite u r x (fun z => tag W (f z) b))
    (sep : ∀ z, CanWrite.overlay y (fun z => tag W (f z) b) z = x z)
    (localJob : CanWrite u v (marked W f b y) data) :
    CanWrite u (0+r+1+r+v+r) x (marked W f b data) := by
  have localBits : CanWrite u (0+r+1) x y := by
    apply (CanWrite.merge width CanWrite.refl tagged).eq
    intro z
    funext i
    rw [CanWrite.overlay,←sep z,CanWrite.overlay]
    simp
  exact ((localBits.append tagged).follow localJob).append tagged

private theorem backward {α : Type} {q : ℕ} {f : α → W.Segment s} {x y : α → Bits (Position.cutBits b)}
    {data : α → Bits q} (width : Position.cutBits b ≤ u)
    (sep : ∀ z, CanWrite.overlay y (fun z => tag W (f z) b) z = x z)
    (localJob : CanWrite u v (marked W f b data) y) :
    CanWrite u (v+0+1) (marked W f b data) x := by
  have tagged : CanWrite u 0 (marked W f b data) (fun z => tag W (f z) b) :=
    CanWrite.read (fun i => ⟨Fin.natAdd _ i,fun z => Fin.append_right _ _ _⟩)
  exact (CanWrite.merge width localJob tagged).eq sep

theorem codec (pos : 0 < b) (fit : n ≤ b) (lib : Library b (sizeBits b) u)
    (width : Position.cutBits b ≤ u) (le : (v+43)*u ≤ k) (L : Payload W s d N p t b u v) :
    Codec W s d N p t b k := by
  refine ⟨?_,?_,?_,?_⟩
  · exact ((forward width (write_first W s pos fit lib)
      (overlay_first W) L.firstForward).weaken (show _ ≤ v+43 by omega)).limit le
  · exact ((backward width (overlay_first W) L.firstBack).weaken
      (show _ ≤ v+43 by omega)).limit le
  · exact ((forward width (write_last W s pos lib)
      (overlay_last W) L.lastForward).weaken (show _ ≤ v+43 by omega)).limit le
  · exact ((backward width (overlay_last W) L.lastBack).weaken
      (show _ ≤ v+43 by omega)).limit le

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
