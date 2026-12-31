import Fourier.StaircaseEndFormats

/-!
# A departure lemma for either placement of the final cut
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open CliffordT Sweep Peel Strip

variable {N p t b n m : ℕ} {s : Orientation} {W : Tile n} {Y : W.place.Exit s}
    {A : W.Shapes} {d : Orientation} {z : (W.place.active Y).Ends}
    {fit : n ≤ b} {large : b ≤ 2*N}
    (room : externalBits N p t b ≤ Site.fullSize b m)
    (enough : Profile.Fits N p t b (storeSize b) m)
    (inp : W.Crossed Y A d → State (Site.fullSize b m))
    (tag : W.Crossed Y A d → Bits (storeSize b))
    (enter exit : Circuit (Site.fullSize b m))
    (P : Pulse (Profile.space N p t b (storeSize b) (2*b)))

theorem exit_basis (x : W.Crossed Y A d)
    (load : eval enter (inp x) = stage enough (tag x) (empty N p t b))
    (expand : P.exactOp (neutral (tag x) (empty N p t b)) =
      ∑ U, ∑ S, exitWeight W Y A d z x U S •
        neutral (tag x) (newInk W Y A d fit N p t x U S))
    (finish : ∀ U S, Exit.Readable W Y A d z x U S →
      eval exit (stage enough (tag x) (newInk W Y A d fit N p t x U S)) =
        newPage d room U S) :
    (((Pulse.literal enter).thenDo (P.room enough)).thenDo (Pulse.literal exit)).exactOp (inp x) =
      ∑ i, W.outgoingProfile Y A d z x i • ket (W.toBits Y d fit large p t z room i) := by
  rw [Pulse.step,Pulse.step,Pulse.literal_at,Pulse.literal_at,load,stage,padded_at,
    expand,map_sum,map_sum]
  change _ = ∑ i, W.outgoingProfile Y A d z x i •
    newPage d room (W.printLabel Y z i).2.1 (W.printLabel Y z i).2.2
  rw [Exit.sum W Y A d z x (fun U S => newPage d room U S)]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [map_sum,map_sum]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [map_smul,map_smul]
  by_cases h : exitWeight W Y A d z x U S = 0
  · rw [h,zero_smul,zero_smul]
  · exact congrArg (_ • ·) (finish U S (Exit.readable W Y A d z x U S h))

end Fourier.Staircase.Profile.EdgeScan
