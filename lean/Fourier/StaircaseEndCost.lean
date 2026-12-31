import Fourier.StaircaseEndAction

/-!
# Total gate bound for the streaming profiles

Each tag permutation is paid once in each direction for the entire
endpoint. The per-letter part uses the same rate as the older readers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Formats
open CliffordT CliffordT.Synthesis Sweep Peel Strip

variable {N p t b n j k u v : ℕ} {s : Orientation} {W : Tile n} {Y : W.place.Exit s}
    {A : W.Shapes} {d : Orientation} {z : (W.place.active Y).Ends}
    {fit : n ≤ b} {large : b ≤ 2*N} (C : Formats W Y A d z fit large p t k)
    (m : ℕ) (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)

private theorem reorganize (a b c d r f s x y w u g : ℕ)
    (h : a+b+c+d ≤ w+33*u+r*g) :
    a+2*r*f+(6*u+r*(x+s))+b+(c+(6*u+r*(y+s))+d) ≤
      w+45*u+r*(g+(x+y+2*(f+s))) := by linarith only [h]

theorem gates :
    (C.front m ht K P).gates.length + (C.back m ht K Q).gates.length ≤
      180*k + 45*carrier N b + (W.meeting A d).letters*(lineRate K j u v*unit N p b) := by
  have x := Reserve.cost fit K (Reserve.old W Y A d fit) _ le_rfl (Reserve.enter_cost W A d fit P)
  have y := Reserve.cost fit K (Reserve.new W Y A d fit) _ (Nat.le_add_right _ _)
    (Reserve.leave_cost W A d fit Q)
  have f := (C.route m ht).cost K
  have h := C.overhead m ht
  have count : 303*(sizeBits N+2) + ((16*u*unit N p b + 16*v*unit N p b) +
      2*charge K N p t b) ≤ lineRate K j u v*unit N p b := by
    apply (Nat.add_le_add (Nat.mul_le_mul_left 303 (bit_unit N p b))
      (Nat.add_le_add_left (Nat.mul_le_mul_left 2 (charged K large ht)) _)).trans
    rw [lineRate]
    refine le_trans (le_of_eq ?_) (Nat.mul_le_mul_right (unit N p b)
      (show 606+16*(u+v)+2*unitRate K j ≤ 638+60*(u+v)+2*unitRate K j by omega))
    ring
  let r := (W.meeting A d).letters
  simp only [front,back,Pulse.length_then,Pulse.length_room,Pulse.gates_literal,
    Reserve.left,Reserve.right]
  apply (Nat.add_le_add (Nat.add_le_add_right (Nat.add_le_add f x) _)
    (Nat.add_le_add_right (Nat.add_le_add_left y _) _)).trans
  refine le_trans ?_ (Nat.add_le_add_left (Nat.mul_le_mul_left r count) _)
  unfold charge r
  exact reorganize _ _ _ _ _ _ _ _ _ _ _ _ h

end Fourier.Staircase.Profile.EdgeScan.Formats
