import Fourier.StaircaseActiveChannel

/-!
# Pending packet from the actual row amplitudes

Each pair of contributing basis labels is a packet coordinate. Summing
restores the amplitude of one output coordinate. The packet is used
only to prove the action of a fixed word, so its size contributes no
physical register and no repeated invocation of that word.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT RectangleSchedule RectangleSchedule.Geometry Exterior.Batch

variable {ι : Type} {m c q d : ℕ}

abbrev Data (T : ι → Tie m c q) := ∀ i, (T i).Start → ℂ

abbrev Pairs (T : ι → Tie m c q) := Σ i, (T i).Finish × (T i).Start

variable (N p r u : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ) (f : Data T)

def packet : Pending.Packet (Pairs T) (total N p r m u d c q) c q where
  wires := wires N p r m u d c q
  width j := (T j.1).count
  plan j := (T j.1).plan
  first j := (T j.1).first
  last j := (T j.1).last
  lcap j := (T j.1).low
  rcap j := (T j.1).high
  cells j := cells (T j.1).count q
  table j := j.2.2.bits
  context j := destination N p r u z T j.1 j.2.1
  amp j := (T j.1).row b x (f j.1) j.2.2 j.2.1

private theorem singleton {n : ℕ} (v : Bits n) (a : ℂ) :
    EuclideanSpace.single v a = a • ket v := by
  ext i
  simp [ket,EuclideanSpace.basisFun_apply,PiLp.single_apply]

variable (i : ι) (y : (T i).Finish) (j : (T i).Start)

theorem row_input :
    EuclideanSpace.single
      (fill (wires N p r m u d c q) (destination N p r u z T i y)
        (Pending.input c q (T i).plan j.bits)) ((T i).row b x (f i) j y) =
      (T i).row b x (f i) j y • ket (awaitSign N p r u z T i y) := by
  rw [singleton]
  by_cases e : (T i).live j y
  · rw [placedAt N p r u z T i y j e]
  · rw [Tie.row,if_neg e,zero_smul,zero_smul]

theorem row_output :
    EuclideanSpace.single
      (fill (wires N p r m u d c q) (destination N p r u z T i y)
        (Pending.moved c q (T i).plan j.bits))
      (hitPhase (T i).plan j.bits 0 q * (T i).row b x (f i) j y) =
      (T i).term b x (f i) j y • ket (destination N p r u z T i y) := by
  rw [singleton,← Tie.row_sign]
  by_cases e : (T i).live j y
  · rw [finishedAt N p r u z T i y j e]
  · rw [Tie.row,if_neg e,mul_zero,zero_smul,zero_smul]

variable [Fintype ι]

def staged :=
  ∑ i, ∑ y, (T i).stage b x (f i) y • ket (awaitSign N p r u z T i y)

def centered :=
  input N p r u z (panels (outgoing T)) (before (outgoing T) (fun i => (T i).center b x (f i)))

def opened :=
  input N p r u z (panels (incoming T)) (before (incoming T) f)

theorem before_packet : (packet N p r u z T b x f).before = staged N p r u z T b x f := by
  rw [Pending.Packet.before,staged,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [Tie.stage,Finset.sum_smul]
  exact Finset.sum_congr rfl fun j _ => row_input N p r u z T b x f i y j

theorem after_packet : (packet N p r u z T b x f).after = centered N p r u z T b x f := by
  rw [Pending.Packet.after,centered,input,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type]
  refine Fintype.sum_equiv (T i).target.fromStart _ _ fun y => ?_
  change _ = (T i).target.before ((T i).center b x (f i)) ((T i).target.fromStart y) • _
  rw [View.before,Function.comp_apply,Equiv.symm_apply_apply,Tie.center,Finset.sum_smul]
  exact Finset.sum_congr rfl fun j _ => row_output N p r u z T b x f i y j

theorem sign_exact :
    eval (sign N p r m u d c q) (staged N p r u z T b x f) = centered N p r u z T b x f := by
  rw [← before_packet,← after_packet]
  exact (packet N p r u z T b x f).exact

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
