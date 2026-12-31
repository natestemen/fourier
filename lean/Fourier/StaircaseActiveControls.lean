import Fourier.StaircaseActiveMarked

/-!
# The coherent control interface for the reduced exchange

A public counter adds the two active lengths, and a second use erases
both after the exchange. Only terms supported on the matching relation
contribute. Both counter calls have zero approximation error.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Contents Exterior.Batch

variable {ι : Type} [Fintype ι] {m c q d n : ℕ}
    (N p r u w : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ) (f : Data T)

def blanks (k w : ℕ) : Bits n ↪ Bits (n+Counter.tape k w+(w+w)) where
  toFun := Counter.blank k w
  inj' := by
    intro a b h
    funext i
    have e := congrFun h (i.castLE (show n ≤ n+Counter.tape k w+(w+w) by omega))
    simpa only [Counter.blank,Boolean.layout_input] using e

def pad (k w : ℕ) := Code.encode (blanks (n := n) k w)

theorem pad_ket (k w : ℕ) (a : Bits n) :
    pad k w (ket a) = ket (Counter.blank k w a) :=
  Code.basis (blanks (n := n) k w) a

def loaded :=
  ∑ i, ∑ j, f i j • ket (Counter.full (c*q) w
    (source N p r u (labels w z T) T i j) ((T i).reduced j).x ((T i).reduced j).y)

def swapped :=
  ∑ i, ∑ y, ∑ j, (T i).row b x (f i) j y • ket (Counter.full (c*q) w
    (awaitSign N p r u (labels w z T) T i y) ((T i).reduced j).x ((T i).reduced j).y)

def ctl (N p r m u d c q w : ℕ) := (counter N p r m u d c q w).oracle

variable (room : m < 2^w)
include room

theorem load : eval (ctl N p r m u d c q w)
    (pad (c*q) w (opened N p r u (labels w z T) T f)) = loaded N p r u w z T f := by
  simp only [opened,input,loaded,map_sum,map_smul,pad_ket]
  refine Finset.sum_congr rfl fun i _ => ?_
  symm
  refine Fintype.sum_equiv (T i).source.fromStart _ _ fun j => ?_
  change _ = (T i).source.before (f i) ((T i).source.fromStart j) •
    eval (ctl N p r m u d c q w)
      (ket (Counter.blank (c*q) w (source N p r u (labels w z T) T i j)))
  rw [View.before,Function.comp_apply,Equiv.symm_apply_apply,ctl,
    (entering z T i j room).write]

theorem erase : eval (ctl N p r m u d c q w) (swapped N p r u w z T b x f) =
    pad (c*q) w (staged N p r u (labels w z T) T b x f) := by
  simp only [swapped,staged,map_sum,map_smul,pad_ket]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun y _ => ?_
  rw [Tie.stage,Finset.sum_smul]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases h : (T i).live j y
  · rw [ctl,(leaving z T i j room y h).clear]
  · rw [Tie.row,if_neg h,zero_smul,zero_smul]

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
