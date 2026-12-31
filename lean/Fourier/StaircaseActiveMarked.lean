import Fourier.StaircaseActiveLabels

/-!
# The same counter before and after the active exchange

Every contributing row matrix element sees an identical two-part
split at both boundaries. Consequently the active job needs no
retained pre-action tableau to erase these controls.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Port RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel

variable {ι : Type} {m c q d n N p r u w : ℕ}

theorem size_bound (T : Tie m c q) (b : Bool) : T.original b ≤ m := by
  have tip := T.source.balance.symm.le.trans T.source.size
  cases b
  · exact (Nat.sub_le _ _).trans ((rowRank_mono _ (T.plan.bc.trans T.plan.fit)).trans tip)
  · exact (Nat.sub_le _ _).trans tip

variable (z : ι ↪ Bits d) (T : ι → Tie m c q) (i : ι) (x : (T i).Start)
    (room : m < 2^w)

include room

theorem detect (data : Bits (total N p r m u d c q w))
    (tag : data ∘ header N p r m u (d+(w+w)) c q = labels w z T i)
    (bank : data ∘ wires N p r m u (d+(w+w)) c q =
      Pending.input c q (T i).plan x.bits) :
    (counter N p r m u d c q w).Ready data ((T i).reduced x).x ((T i).reduced x).y := by
  let J := counter N p r m u d c q w
  have lengths (b : Bool) :
      data ∘ J.start b = Digit.binary w ((T i).original b) := by
    funext j
    have h := congrFun tag (Fin.natAdd d (if b then Fin.natAdd w j else j.castAdd w))
    cases b <;> simp only [labels,Function.Embedding.coeFn_mk,Fin.append_right,Fin.append_left,
      Counter.label,Bool.false_eq_true,↓reduceIte] at h <;> exact h
  have left : data ∘ J.hits false = (T i).lowBank x :=
    funext fun j => (congrFun bank (Pending.entry false j)).trans (Pending.first_entry _ _ _)
  have right : data ∘ J.hits true = (T i).highBank x :=
    funext fun j => (congrFun bank (Pending.entry true j)).trans (Pending.second_entry _ _ _)
  change J.Ready _ _ _
  refine ⟨(congrFun bank (Pending.checkBit (c*q) false)).trans (Pending.check_clean _ _ _),?_,?_⟩
  · rw [left,lengths,Digit.binary_value _ _ ((size_bound _ _).trans_lt room)]
    exact (T i).low_width x
  · rw [right,lengths,Digit.binary_value _ _ ((size_bound _ _).trans_lt room)]
    exact (T i).high_width x

theorem entering :
    (counter N p r m u d c q w).Ready (source N p r u (labels w z T) T i x)
      ((T i).reduced x).x ((T i).reduced x).y :=
  detect z T i x room _ (observe _ _ _ _) (extractIn _ _ _ _ _ _ _ _)

omit room in
theorem header_safe {W : ℕ} (space : 2 ≤ W)
    (v : Bits (Prefix.full m n c q (d+1) W)) (a : Bits (Pending.size (c*q))) :
    fill (TapeOrder.wires m n c q (d+1) space) v a ∘ position m n c q d W =
      v ∘ position m n c q d W :=
  funext fun j => fill_outside _ _ _ _ (apart space j)

theorem leaving (y : (T i).Finish) (live : (T i).live x y) :
    (counter N p r m u d c q w).Ready (awaitSign N p r u (labels w z T) T i y)
      ((T i).reduced x).x ((T i).reduced x).y := by
  apply detect z T i x room
  · rw [← placedAt N p r u _ _ _ _ _ live]
    exact (header_safe (n := Lists.count N p r m) (W := scratch N p r m u)
      (m := m) (d := d+(w+w)) (c := c) (q := q) two
      (destination N p r u (labels w z T) T i y) (Pending.input c q (T i).plan x.bits)).trans
      (observe (N := N) (p := p) (r := r) (u := u)
        (labels w z T) (panels (outgoing T)) i ((T i).target.fromStart y))
  · rw [← placedAt N p r u _ _ _ _ _ live]
    exact funext (fill_apply _ _ _)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
