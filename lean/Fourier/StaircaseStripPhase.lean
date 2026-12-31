import Fourier.StaircaseStripLines
import Fourier.StaircaseStripMass

/-!
# Alternating signs without an expanded word

The parity of the inclusive rank is the XOR of the lengths of
all completed intervals. A single additional sign converts the
inclusive count to the zero-based rank. Empty records are harmless.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Lines
open Finset Strip

variable {r k : ℕ} {w : Fin k → ℕ} {B : Lines r} (z : B.Lists w)

def unitFactor (s : Orientation) (t x : ℕ) : ℝ := if x ≤ t then s.phase else 1

def factor (s : Orientation) (t l h : ℕ) : ℝ :=
  if h ≤ t then s.phase ^ (h-l) else 1

theorem interval (s : Orientation) (i : B.Active) (j : Fin r) :
    ∏ x ∈ Ioc (B.lo j) (B.hi j), unitFactor s (B.hi i.val) x =
      factor s (B.hi i.val) (B.lo j) (B.hi j) := by
  unfold factor
  split
  · next h =>
    calc
      _ = ∏ _x ∈ Ioc (B.lo j) (B.hi j), s.phase :=
        prod_congr rfl fun x hx => if_pos ((mem_Ioc.mp hx).2.trans h)
      _ = _ := by rw [prod_const,Nat.card_Ioc]
  · next h =>
    have lt := B.gap (B.mono.lt_iff_lt.mp (lt_of_not_ge h))
    exact prod_eq_one fun x hx => if_neg (not_le.mpr (lt.trans (mem_Ioc.mp hx).1))

theorem through (s : Orientation) (i : B.Active) :
    (∏ j, unitFactor s (B.hi i.val) (w j)) = s.phase ^ ((z.rank i).val+1) := by
  rw [← z.at_rank,show (fun j => unitFactor s (w (z.rank i)) (w j)) =
    (fun j => if j ≤ z.rank i then s.phase else 1) by
      funext j; simp only [unitFactor,z.sorted.le_iff_le]]
  rw [← prod_filter,show univ.filter (fun j => j ≤ z.rank i) = Iic (z.rank i) by ext; simp,
    prod_const,Fin.card_Iic]

theorem rank_sign (s : Orientation) (i : B.Active) :
    s.phase * (∏ j, factor s (B.hi i.val) (B.lo j) (B.hi j)) =
      s.phase ^ (z.rank i).val := by
  have en : ∏ j, factor s (B.hi i.val) (B.lo j) (B.hi j) =
      ∏ l : B.Active, factor s (B.hi i.val) (B.lo l.val) (B.hi l.val) := by
    symm
    apply Fintype.prod_of_injective Subtype.val Subtype.val_injective
    · intro j h
      have he : B.hi j ≤ B.lo j := by
        exact le_of_not_gt (fun e => h ⟨⟨j,e⟩,rfl⟩)
      simp [factor,Nat.sub_eq_zero_of_le he]
    · exact fun _ => rfl
  have e := z.partition (unitFactor s (B.hi i.val))
  simp only [interval s i] at e
  rw [en,← e,through z s i,pow_succ',← mul_assoc]
  cases s <;> simp [Orientation.phase]

end Fourier.Staircase.Peel.Lines
