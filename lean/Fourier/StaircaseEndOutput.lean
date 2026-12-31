import Fourier.StaircaseEndChange

/-!
# Physical endpoint words for the compact sweep

The only computation required of the one-way encoder is to pack the
coordinate pairs into the clipped edge packets, copy the pending bits
and initialize the resident list at the left boundary. The proof of
the inverse does not appeal to injectivity or a decoder lookup table.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream.Encoder
open RectangleSchedule RectangleSchedule.Geometry Sweep Sweep.Mobile.MeetingEdge
open CliffordT Equiv

variable {b m h r q k N p t : ℕ} {g H : Geometry} {f : Frontier} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q} (I : Install m h R)
    (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (P : Query (allocation N p t b) b k) (D : Encoder R h k (Site.fullSize b m))
    (T : Port.Lists.Format N p t b)

def Rebuilds (L : YoungDiagram) := ∀ tag : Bits (storeSize b),
  D.compress.program.answer D.compress.output tag = Reserve.cache room R I.script.fit T L tag

def readout (π : Perm (Fin (storeSize b))) :=
  D.word I.script.fit av room P (Reserve.sourceField I.wires)
    (Reserve.rename (Wire.suppliedField b m) π.symm)

theorem readout_cost (π : Perm (Fin (storeSize b))) :
    (D.readout I av room P π).length ≤ D.price (Store.count H f) := by
  apply (D.word_cost _ _ _ _ _ _).trans
  erw [Reserve.source_cost,Reserve.rename_cost,Wire.supplied_cost,zero_add,add_zero]

variable (small : b ≤ 2*N) (norm : Port.Lists.Canonical T) (good : R.Fits g)
    (le : g.capacity ≤ H.capacity) (sgn : g.sign = H.sign) (space : Store.count g f ≤ 2*b)
    (ok : D.Rebuilds I room T g.left)

include small norm good sgn ok in
theorem convert (x : g.Cut f cs → ℂ) :
    eval (D.readout I av room P (Reserve.perm le space room cs)) (I.state T x) = recorded b m x := by
  rw [I.expand,recorded,map_sum]
  apply Finset.sum_congr rfl
  intro y _
  rw [map_smul]
  apply congrArg (_ • ·)
  let π := Reserve.perm le space room cs
  have link := (ok (Reserve.code H b y)).trans
    (Reserve.cache_at av good.limit room le R I.script.fit T sgn y)
  have hit := D.word_at I.script.fit av room P (Reserve.sourceField I.wires)
    (Reserve.rename (Wire.suppliedField b m) π.symm) T small norm good y link
  have e : Reserve.code H b y ∘ π.symm = Store.code b (bitReserve b) y := by
    rw [← Reserve.perm_code le space room]
    funext i
    simp only [Function.comp_apply,π,Equiv.apply_symm_apply]
  simp only [Reserve.rename,e] at hit
  exact hit

end Fourier.Staircase.Profile.EdgeScan.Stream.Encoder
