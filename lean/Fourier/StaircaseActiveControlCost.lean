import Fourier.StaircaseActiveControls

/-!
# Cost of introducing and erasing the active split

The two original lengths in the tag, the full subtraction tape and
the answer wires are all included in the width. The distance identity
is exact for arbitrary amplitudes, including across distinct sectors.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Contents Primary

variable {ι : Type} [Fintype ι] {N p r u w m c q d b : ℕ}

abbrev width (N p r m u d c q w : ℕ) :=
  total N p r m u d c q w + Counter.tape (c*q) w + (w+w)

def wrap (N p r m u d c q w : ℕ) (C : Circuit (width N p r m u d c q w)) :=
  ctl N p r m u d c q w ++ C ++ ctl N p r m u d c q w

theorem dist_eq (z : ι ↪ Bits d) (T : ι → Tie m c q) (b x : ℕ) (f : Data T)
    (room : m < 2^w) (C : Circuit (width N p r m u d c q w)) :
    dist (eval (wrap N p r m u d c q w C)
      (pad (c*q) w (opened N p r u (labels w z T) T f)))
      (pad (c*q) w (staged N p r u (labels w z T) T b x f)) =
    dist (eval C (loaded N p r u w z T f)) (swapped N p r u w z T b x f) := by
  rw [wrap,eval_append,eval_append,load N p r u w z T f room,
    ← erase N p r u w z T b x f room]
  exact (eval _).isometry.dist_eq _ _

theorem price (big : M ≤ b) (wide : b ≤ m)
    (C : Circuit (width N p r m u d (Exchange.slots b m) (steps b m) w)) :
    (wrap N p r m u d (Exchange.slots b m) (steps b m) w C).length ≤
      C.length + 3004*b*w := by
  have bounded := Nat.mul_le_mul_right w (bits_fit big wide)
  have positive : 1 ≤ b := (by decide : 1 ≤ M).trans big
  have hw := Nat.mul_le_mul_right w positive
  have hc := (counter N p r m u d (Exchange.slots b m) (steps b m) w).gates
  rw [wrap,List.length_append,List.length_append,ctl]
  unfold bits at bounded
  simp only [Nat.mul_assoc,Nat.one_mul] at bounded hw hc ⊢
  omega

theorem extra (big : M ≤ b) (wide : b ≤ m) :
    width N p r m u d (Exchange.slots b m) (steps b m) w ≤
      Rect.total N p r m u d (Exchange.slots b m) (steps b m) + 54*b*w := by
  have bounded := Nat.mul_le_mul_right w (bits_fit big wide)
  have positive : 1 ≤ b := (by decide : 1 ≤ M).trans big
  have hw := Nat.mul_le_mul_right w positive
  unfold bits at bounded
  unfold width total Rect.total Prefix.full Prefix.size Counter.tape
  rw [show Exchange.slots b m * steps b m * (5*w) =
      5*(Exchange.slots b m * steps b m * w) by ring]
  simp only [Nat.mul_assoc,Nat.one_mul] at bounded hw ⊢
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
