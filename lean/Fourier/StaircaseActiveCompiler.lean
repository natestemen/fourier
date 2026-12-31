import Fourier.StaircaseActiveSites

/-!
# Public active-cell compiler for exchange

A fixed set of four Boolean programs drives every live slot, including
the last column. All inputs other than the canonical profile convention
are standard fixed-width operations listed in `Library`.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Budget Sweep Port

variable {m N p r u : ℕ} (pos : 0 < m) (small : m ≤ 2*N) (F : Lists.Format N p r m)
    (normal : Lists.Canonical F) (lib : Library (6*ambient m) (allocation N p r m).d u)

private theorem bits (small : m ≤ 2*N) : sizeBits m ≤ 2+sizeBits N := by
  have bound : Layout.ceilLog (m+1) ≤ Layout.ceilLog (N+1) + 1 := by
    rw [Layout.ceilLog_le_iff,pow_succ]
    have := Layout.ceilLog_cover (N+1)
    omega
  unfold sizeBits
  omega

def setup : Setup m (allocation N p r m) u where
  pos := ambient_pos pos
  size := by
    unfold ambient
    apply Nat.ceil_le.mpr
    have h : (1:ℝ) ≤ m := by exact_mod_cast pos
    exact (Real.sqrt_le_iff.mpr ⟨by positivity,by nlinarith⟩)
  depth := depth N p r m
  digits := bits small
  space := by
    change m+2 < 2^(2+sizeBits N)
    unfold sizeBits
    rw [pow_add,pow_add]
    have := Layout.ceilLog_cover (N+1)
    omega
  slots := by
    change 0 < Nat.sqrt (2*m)+1-1
    rw [Nat.add_sub_cancel,Nat.sqrt_pos]
    omega
  bound := rank_price pos
  library := lib
  data := F.rows
  normal := normal

def compiler : Adapter m (Lists.count N p r m) where
  before := (Sites.valley small p r).enter (setup pos small F normal lib)
    (Sites.valley_ok small p r)
  after := (Sites.peak small p r).leave (setup pos small F normal lib)
    (Sites.peak_ok small p r)

theorem cost : (compiler pos small F normal lib).price ≤ 35988*u := by
  let B := setup pos small F normal lib
  have l := ((Sites.valley small p r).valley_pair B (Sites.valley_ok small p r)).1
  have r := ((Sites.peak small p r).peak_pair B (Sites.peak_ok small p r)).1
  exact (Nat.add_le_add l r).trans_eq (Nat.add_mul 18755 17233 u).symm

theorem codeIn (K : Synthesis.Routine) (S : Site m) (z : S.Live)
    (i : (RectangleSchedule.Geometry.physicalTile z.val).Source) :
    (Sites.valley small p r).ready (setup pos small F normal lib) ⟨S,z,i⟩ =
      (Lists.labels small K F).first S z i := by
  unfold Layer.ready Layer.banks Layer.R Layer.S packet
  simp only [Lists.labels,Sites.valley,Lists.source,Raw.left,leftBits, setup]
  rfl

theorem codeOut (K : Synthesis.Routine) (S : Site m) (z : S.Live)
    (i : (RectangleSchedule.Geometry.physicalTile z.val).Target) :
    (Sites.peak small p r).ready (setup pos small F normal lib) ⟨S,z,i⟩ =
      (Lists.labels small K F).last S z i := by
  unfold Layer.ready Layer.banks Layer.R Layer.S packet
  simp only [Lists.labels,Sites.peak,Lists.target,Raw.right,rightBits, setup]
  rfl

theorem correct (K : Synthesis.Routine) :
    (compiler pos small F normal lib).Correct (Lists.labels small K F) where
  enter S z i := by
    rw [← codeIn pos small F normal lib K]
    exact ((Sites.valley small p r).valley_pair (setup pos small F normal lib)
      (Sites.valley_ok small p r)).2 ⟨S,z,i⟩
  leave S z i := by
    rw [← codeOut pos small F normal lib K]
    exact ((Sites.peak small p r).peak_pair (setup pos small F normal lib)
      (Sites.peak_ok small p r)).2 ⟨S,z,i⟩

variable {ι : Type} {d c q : ℕ} (z : ι ↪ Bits d) (P : ι → Panel m c q)

theorem valid (K : Synthesis.Routine) (w : ℕ) :
    ((compiler pos small F normal lib).arithmetic c q d w).Valid (Lists.labels small K F)
      (tagged z P) P :=
  (compiler pos small F normal lib).valid _ (correct pos small F normal lib K) z P w

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
