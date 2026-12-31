import Fourier.StaircaseStripImages
import Fourier.StaircaseSweepModes

/-!
# Public parameters shared by the staircase sweeps

Use the same precision, grid and number of modes as the mixed cells.
The strip word uses one additional bit to distinguish a blank letter.
No count or plan depends on the private Young shapes.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Public
open CliffordT CliffordT.Synthesis Contents Strip Young FiniteExterior Sweep

def rows (b : ℕ) := Nat.sqrt (2*b)

variable {N p t b j m n k u l h : ℕ}

theorem small (b : ℕ) : rows b ≤ b := by
  have e : Nat.sqrt (2*b) < b+1 := Nat.sqrt_lt.mpr (by nlinarith)
  exact Nat.le_of_lt_succ e

theorem spare (N p t b : ℕ) : rows b < (allocation N p t b).K := Nat.lt_succ_self _

theorem precision (le : l ≤ 2*N) :
    l * tol (allocation N p t b).r ≤ tol (localBits N p t) := by
  have hn : 2*N ≤ 2^sizeBits N := by
    rw [sizeBits,pow_add]
    have := Fourier.Layout.ceilLog_cover (N+1)
    omega
  have hr : (l:ℝ) ≤ 2^sizeBits N := by exact_mod_cast le.trans hn
  apply le_trans (mul_le_mul_of_nonneg_right hr (tol_nonneg _))
  change (2:ℝ)^sizeBits N * tol (localBits N p t+sizeBits N) ≤ _
  unfold tol
  rw [pow_add,mul_one_div,div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

theorem fits {B : YoungDiagram} (area : B.card ≤ b) (size : b ≤ 2*N) :
    b+B.card+rows b < 2^(allocation N p t b).d := by
  apply lt_of_le_of_lt _ (show 3*b < 2^(allocation N p t b).d from
    DiagramWindow.grid_range (p := p) (r := t) size)
  have := small b
  omega

theorem capacity (s : Orientation) {B : YoungDiagram} (area : B.card ≤ b) :
    Diagram.count s B ≤ rows b :=
  (Diagram.capacity _ _).trans (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ area))

variable {κ : Shape m} {ν : Shape n} {s : Orientation}

def entry (p t : ℕ) (cap : n ≤ b) (size : b ≤ 2*N)
    (v : StripSeed.Valid s κ.val ν.val) (len : n = m+k) (T : Tableau κ)
    (slots : Fin l ↪ Fin h) (length : k ≤ l) (bits : Bits u)
    (w : Tape.words h (allocation N p t b).d)
    (free : ∀ i, w (slots i) = fun _ => false) :
    Entry (allocation N p t b) (rows b) u b slots where
  m := m
  n := n
  k := k
  lo := κ
  hi := ν
  mode := s
  valid := v
  len := len
  base := T
  fits := fits (ν.property.trans_le cap) size
  offset := ν.property.trans_le cap
  room := capacity s (ν.property.trans_le cap)
  bound := length
  bits := bits
  tape := w
  free := free

def scale (j : ℕ) := 8*(j+11)+1

theorem root (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    (plan (allocation N p t b)).D ≤ scale j*(sizeBits N+p) := by
  have e : (plan (allocation N p t b)).D = (allocation N p t b).D+1 := by
    simp only [plan,Fmm.Square.starPlan,Plan.D]
    omega
  rw [e,scale,Nat.add_mul,one_mul]
  exact Nat.add_le_add (allocation_root size ht)
    (by unfold sizeBits; omega)

def rate (K : Routine) (j : ℕ) := 10^26*(K.factor+1)*scale j^6

theorem letter (K : Routine) (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Step.cost (allocation N p t b) K ≤ rate K j * (allocation N p t b).K * (sizeBits N+p)^6 := by
  unfold Step.cost rate
  apply (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (root (p := p) size ht) 6)).trans
  exact le_of_eq (by ring)

def word (N p t b u : ℕ) (K : Routine) (f : Fin l ↪ Fin h) :=
  Tape.circuit (allocation N p t b) u (rows b) K (spare N p t b).le f

theorem price (K : Routine) (size : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (f : Fin l ↪ Fin h) :
    (word N p t b u K f).length ≤ l*(rate K j*(allocation N p t b).K*(sizeBits N+p)^6) :=
  (Tape.gates _ _ _ _ _ _).trans (Nat.mul_le_mul_left _ (letter K size ht))

theorem packet (K : Routine) (size : b ≤ N) (ht : t ≤ (N+1)^j)
    (f : Fin l ↪ Fin h) (short : l ≤ Sweep.width b) :
    (word N p t b u K f).length ≤ rate K j*(allocation N p t b).K*(sizeBits N+p)^7 := by
  apply (price K (show b ≤ 2*N by omega) ht f).trans
  have q : l ≤ sizeBits N + p := (short.trans (Sweep.width_bits size)).trans (Nat.le_add_right _ _)
  exact (Nat.mul_le_mul_right _ q).trans_eq (by ring)

theorem space (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Tape.wires (allocation N p t b) u (rows b) h ≤ h*(2+sizeBits N+1)+u+
      10^23*(allocation N p t b).K*scale j^5*(sizeBits N+p)^5 := by
  apply (Tape.space _ _ _ (spare N p t b).le h).trans
  apply Nat.add_le_add_left
  unfold Step.workspace
  exact (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (root (p := p) size ht) 5)).trans_eq
    (by ring)

end Fourier.Staircase.Peel.Public
