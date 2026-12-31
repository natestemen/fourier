import Fourier.StaircaseProfileCountEdges

/-!
# Erasing the unmatched size headers

The inverse of the public scan removes all short headers. A wire
permutation then moves the two remaining fields, the cut and the
one-line matching, to the strip sampler without changing either.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT Sweep Peel Strip

namespace Pulse

theorem room_eval {q Q : ℕ} (fit : q ≤ Q) (G : Circuit q) (x : State q) :
    eval ((literal G).room fit).gates (padded fit (blank _) x) =
      padded fit (blank _) (eval G x) := by
  have e := ((literal G).room fit).close (padded fit (blank _) x)
  rw [err_room,err_literal,zero_mul,padded_at,literal_at] at e
  exact dist_le_zero.mp e

end Pulse
namespace Factor

variable {N p t b m n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)

include large in
theorem bits : sizeBits b ≤ sizeBits N+2 := by
  have h : Fourier.Layout.ceilLog (b+1) ≤ Fourier.Layout.ceilLog (N+1)+2 := by
    apply Fourier.Layout.ceilLog_le_iff.mpr
    rw [pow_add]
    have := Fourier.Layout.ceilLog_cover (N+1)
    omega
  rw [sizeBits,sizeBits]
  omega

variable (enough : radixWidth N p t b ≤ Site.fullSize b m)
    (tapes : Fits N p t b (tagWidth b) m)

def load := ((Pulse.literal ((banks W A d fit large).scan (scans W Y A d fit)
    (allocation N p t b).r (bits large))).room enough).gates

def shell (enough : radixWidth N p t b ≤ Site.fullSize b m) :=
  ((Wire.Field.identity (tagWidth b)).radix (allocation N p t b).r
    (r := sizeBits N) (h := 2*b) (fun _ => blank _)).expand enough

def bay (tapes : Fits N p t b (tagWidth b) m) :=
  ((Wire.Field.identity (tagWidth b)).tray N p t b).expand (Q := Site.fullSize b m) tapes

def reset := reverse (load W Y A d fit large enough) ++ (shell enough).word (bay tapes)

theorem load_cost :
    (load W Y A d fit large enough).length ≤ (W.meeting A d).letters*(303*(sizeBits N+2)) := by
  erw [load,Pulse.length_room,Pulse.gates_literal,Pair.scan,List.length_append]
  refine (Nat.add_le_add (Lane.scan_cost _ _ _ _) (Lane.scan_cost _ _ _ _)).trans_eq ?_
  rw [← Nat.add_mul,volume,volume,Nat.add_comm]
  rfl

theorem shell_cost : (shell enough).cost = 0 := by
  have h : RectangleSchedule.UnitGrid.Chunks.Binary.fields
      (fun _ : Fin (2*b) => blank (sizeBits N+2)) = blank _ := rfl
  unfold shell
  erw [Wire.Field.expand_cost]
  simp only [Wire.Field.radix,Wire.Field.scratch_cost,Wire.Field.cost_pre,Wire.ones_blank,h,
    Wire.Field.cost_id,add_zero]

theorem bay_cost : (bay tapes).cost = 0 := by
  unfold bay
  erw [Wire.Field.expand_cost]
  simp

theorem cost_reset :
    (reset W Y A d fit large enough tapes).length ≤
      (W.meeting A d).letters*(303*(sizeBits N+2)) + 3*tagWidth b := by
  rw [reset,List.length_append,reverse_length]
  refine Nat.add_le_add (load_cost W Y A d fit large enough) ((Wire.Field.length _ _).trans ?_)
  rw [shell_cost,bay_cost,zero_add,add_zero]

variable (x : W.Packed Y A d) (a : Choice W Y A d x)

theorem loaded :
    eval (load W Y A d fit large enough) (ket ((shell enough).code (marked W Y A d x b a))) =
      freshShort W Y A d fit large x enough a := by
  rw [load,shell]
  erw [Wire.Field.expand_ket,Wire.Field.radix_ket,Pulse.room_eval]
  have correct := (banks W A d fit large).scan_apply (scans W Y A d fit) (allocation N p t b).r
    (bits large) (marked W Y A d x b a) (short W Y A d x) (reports W Y A d fit x a)
  exact congrArg (padded enough (blank _)) correct

theorem reset_at :
    eval (reset W Y A d fit large enough tapes) (freshShort W Y A d fit large x enough a) =
      stage tapes (marked W Y A d x b a) (empty N p t b) := by
  rw [reset,eval_append,← loaded W Y A d fit large enough x a,eval_reverse,
    LinearIsometryEquiv.symm_apply_apply,Wire.Field.acts,bay]
  erw [Wire.Field.expand_ket,Wire.Field.tray_ket]
  rfl

end Factor
end Fourier.Staircase.Profile
