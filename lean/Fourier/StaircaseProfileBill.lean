import Fourier.StaircaseProfilePrograms

/-!
# Price the complete endpoint words from Boolean instruction counts

The public line count bounds the number of program evaluations. Each
program uses its own count once on entry and once on exit, reusing
the same sampler workspace. The fixed wire moves and header scan are
included in the gate bill.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip

variable {N p t b m q n j k : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}

theorem bit_unit (N p b : ℕ) : sizeBits N+2 ≤ 2*unit N p b := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have f : sizeBits N+p ≤ (sizeBits N+p)^6 := le_self_pow₀ (by omega) (by decide)
  have g : (sizeBits N+p)^6 ≤ unit N p b := Nat.le_mul_of_pos_left _ (Nat.succ_pos _)
  omega

theorem side_unit (N p t b : ℕ) : side N p t b ≤ 3*unit N p b := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have f : sizeBits N+p ≤ (sizeBits N+p)^6 := le_self_pow₀ (by omega) (by decide)
  have g : (allocation N p t b).d + 1 ≤ 3*(sizeBits N+p)^6 := by
    simp only [allocation]
    omega
  exact (Nat.mul_le_mul (Nat.le_succ _) g).trans_eq (by rw [unit,Track.cap,Nat.succ_eq_add_one,Nat.mul_left_comm])

namespace Menus

variable (L : Menus W A d N p t b q)

def Counts (u : ℕ) := ∀ c i (hi : i < W.runs A d c),
  (L c i hi).count ≤ W.reserved A d c i * (u*unit N p b)

theorem budget {u : ℕ} (h : L.Counts u) : L.Price ((60*u+16)*unit N p b) := by
  intro c i hi
  have h1 := side_unit N p t b
  have h2 := bit_unit N p b
  have h3 := h c i hi
  have h4 : 0 < W.reserved A d c i := (line_positive _ _ i).mp hi
  have h5 := Nat.le_mul_of_pos_left (unit N p b) h4
  unfold perLine
  conv_rhs => rw [Nat.add_mul,Nat.mul_add,Nat.mul_assoc,Nat.mul_left_comm _ 60,Nat.mul_left_comm _ 16]
  omega

end Menus

def lineRate (K : Routine) (j u v : ℕ) := 638 + 60*(u+v) + 2*unitRate K j

namespace Programs
variable (P : Programs W Y A d z fit large p t k) (ht : t ≤ (N+1)^j)
    (K : Routine)

theorem endpoints {u v : ℕ} (left : P.left.Counts u) (right : P.right.Counts v) :
    (((P.install m ht).old.pulse K).gates.length + ((P.install m ht).new.pulse K).gates.length) ≤
      180*k+33*carrier N b + (W.meeting A d).letters*(lineRate K j u v*unit N p b) := by
  let D := P.install m ht
  have a := D.old.cost K (P.left.paid (P.left.budget left))
  have e := D.new.cost K (P.right.paid (P.right.budget right))
  have h : adapters D.old D.new ≤
      180*k+33*carrier N b + (W.meeting A d).letters*(303*(sizeBits N+2)) :=
    D.charge.trans (Nat.add_le_add_right (P.format_price ht) _)
  have f := charged (p := p) K large ht
  have bit := bit_unit N p b
  let Q := (W.meeting A d).letters
  have comb : 303*(sizeBits N+2) + ((60*u+16)*unit N p b + (60*v+16)*unit N p b +
      2*charge K N p t b) ≤ lineRate K j u v*unit N p b := by
    apply (Nat.add_le_add (Nat.mul_le_mul_left 303 bit)
      (Nat.add_le_add_left (Nat.mul_le_mul_left 2 f) _)).trans_eq
    rw [lineRate]
    ring
  apply (Nat.add_le_add a e).trans
  apply le_trans _ (Nat.add_le_add_left (Nat.mul_le_mul_left Q comb) _)
  conv_rhs => rw [Nat.mul_add Q,← Nat.add_assoc]
  apply le_trans _ (Nat.add_le_add_right h _)
  rw [adapters,charge]
  dsimp only [Q]
  exact le_of_eq (by ring)

end Programs
end Fourier.Staircase.Profile
