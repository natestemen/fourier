import Fourier.FmmSeriesTerm

/-!
# Assembling the exact box logarithm and the final mass polynomial

The expression pair represents the stated numerator and denominator
separately. Thus there is a single rounding, also for a negative log.
The constant atanh(1/3) is computed publicly, independently of the
database. Both expressions have linear operation counts.
-/

namespace Fourier.Fmm.Integer.Expression
open CliffordT.Boolean.Arithmetic.RingTape
variable {α : Type}

def literal (q : Fraction) : Ratio α := ⟨.lit q.num,.lit q.den⟩

def plus (u v : Ratio α) : Ratio α :=
  ⟨.add (.mul u.num v.den) (.mul v.num u.den),.mul u.den v.den⟩

def times (u : Ratio α) (x : Term α) : Ratio α := ⟨.mul x u.num,u.den⟩

def shifted (p : ℕ) (u : Ratio α) : Ratio α := ⟨.mul u.num (.lit (2^p)),u.den⟩

def rounded (p : ℕ) (u : Ratio α) :=
  shifted p (plus u (literal ⟨1,2^(p+1),by positivity⟩))

theorem lit_realizes (q : Fraction) (s : α → ℤ) : Realizes (literal q) s q := ⟨rfl,rfl⟩

theorem Realizes.plus {u v : Ratio α} {s : α → ℤ} {t q : Fraction}
    (hu : Realizes u s t) (hv : Realizes v s q) :
    Realizes (plus u v) s (t.plus q) := by
  simp [Realizes,Expression.plus,Fraction.plus,hu.1,hu.2,hv.1,hv.2]

theorem Realizes.times {u : Ratio α} {s : α → ℤ} {t : Fraction}
    (hu : Realizes u s t) (x : Term α) : Realizes (times u x) s (t.times (x.eval s)) := by
  simp [Realizes,Expression.times,Fraction.times,hu.1,hu.2]

def centerTerm (p : ℕ) (offset lower upper : Term α) :=
  plus (times (literal (odd p 1 3 (by decide))) offset) (oddTerm p lower upper)

def seriesTerm (p : ℕ) (offset lower upper c : Term α) (σ : ℤ) (M : ℕ → Term α) :=
  plus (times (centerTerm p offset lower upper) (M 0)) (times (powerTerm p c σ M) (.lit (-1)))

theorem series_realizes (p r : ℕ) (offset lower upper c : Term α)
    (σ : ℤ) (M : ℕ → Term α) (s : α → ℤ)
    (hc : c.eval s ≠ 0) (hs : |c.eval s| = σ*c.eval s)
    (hr : offset.eval s = (r:ℤ)-1)
    (hl : lower.eval s = |c.eval s|-2^r)
    (hu : upper.eval s = |c.eval s|+2^r) :
    Realizes (seriesTerm p offset lower upper c σ M) s
      (series p r (c.eval s) hc (fun i => (M i).eval s)) := by
  have hp : 0 < upper.eval s := by rw [hu]; have := abs_nonneg (c.eval s); positivity
  have ho := odd_realizes p lower upper s hp
  have he := (((lit_realizes (odd p 1 3 (by decide)) s).times offset).plus ho).times (M 0)
  simp only [hr,hl,hu] at he
  exact he.plus ((power_realizes p c σ M s hc hs).times (.lit (-1)))

theorem common_ops (n : ℕ) (c : Term α) (σ : ℤ) :
    (common n c σ).ops = n*(c.ops+2)+1 := by
  simp [common,Term.mul,Term.ops,Term.power_ops,add_assoc]

theorem odd_ops (p : ℕ) (u c : Term α) :
    (oddTerm p u c).ops ≤ u.ops+c.ops+3+p*(2*u.ops+4*c.ops+10) := by
  have h := Term.homogeneous_ops p (Term.mul u u) (Term.mul c c)
    (fun i => .lit (2*(((2*p).factorial / (2*i+1):ℕ):ℤ))) (L := 0) (fun _ _ => le_rfl)
  unfold Ratio.ops oddTerm
  dsimp only
  rw [common_ops]
  simp only [Term.mul,Term.ops] at h ⊢
  linarith only [h]

theorem power_ops (p : ℕ) (c : Term α) (σ : ℤ) (M : ℕ → Term α) {L : ℕ}
    (hm : ∀ i ≤ p, (M i).ops ≤ L) :
    (powerTerm p c σ M).ops ≤ 2 + p*(2*c.ops+L+7) := by
  have h := Term.homogeneous_ops p (.lit 1) c
    (fun i => .mul (M (i+1)) (.lit ((p.factorial/(i+1):ℕ):ℤ))) (L := L+1)
    (fun i hi => by simp [Term.mul,Term.ops,hm _ hi])
  unfold Ratio.ops powerTerm
  dsimp only
  rw [common_ops]
  simp only [Term.mul,Term.ops] at h ⊢
  linarith only [h]

theorem exp_ops (p : ℕ) (x : Term α) : (expTerm p x).ops ≤ 16*p*(x.ops+4) := by
  unfold Ratio.ops expTerm
  dsimp only
  rw [Term.ops,add_zero]
  exact Term.homogeneous_ops _ _ _ _ (L := 0) (fun _ _ => le_rfl)

theorem plus_ops (u v : Ratio α) : (plus u v).ops ≤ 2*(u.ops+v.ops)+4 := by
  simp only [Ratio.ops,plus,Term.add,Term.mul,Term.ops]
  omega

theorem times_ops (u : Ratio α) (x : Term α) : (times u x).ops = u.ops+x.ops+1 := by
  simp only [Ratio.ops,times,Term.mul,Term.ops]
  omega

theorem shifted_ops (p : ℕ) (u : Ratio α) : (shifted p u).ops = u.ops+1 := by
  simp only [Ratio.ops,shifted,Term.mul,Term.ops]
  omega

theorem round_ops (p b : ℕ) (x : Term α) :
    (rounded b (expTerm p x)).ops ≤ 32*p*(x.ops+4)+5 := by
  rw [rounded,shifted_ops]
  have h := plus_ops (expTerm p x) (literal ⟨1,2^(b+1),by positivity⟩)
  have e : (literal (α := α) ⟨1,2^(b+1),by positivity⟩).ops = 0 := rfl
  rw [e] at h
  linarith only [h,exp_ops p x]

theorem box_ops (p : ℕ) (offset lower upper c : Term α) (σ : ℤ) (M : ℕ → Term α)
    (ho : offset.ops ≤ 10) (hl : lower.ops ≤ 10) (hu : upper.ops ≤ 10)
    (hc : c.ops ≤ 10) (hm : ∀ i ≤ p, (M i).ops ≤ 10) :
    (shifted p (seriesTerm p offset lower upper c σ M)).ops ≤ 400*(p+1) := by
  have a := odd_ops p lower upper
  have b := power_ops p c σ M hm
  have e := plus_ops (times (literal (odd p 1 3 (by decide))) offset) (oddTerm p lower upper)
  have d := plus_ops (times (centerTerm p offset lower upper) (M 0))
    (times (powerTerm p c σ M) (.lit (-1)))
  have hz : (literal (α := α) (odd p 1 3 (by decide))).ops = 0 := rfl
  rw [times_ops,hz] at e
  rw [times_ops,times_ops,Term.ops] at d
  rw [shifted_ops,seriesTerm]
  unfold centerTerm at d ⊢
  have q : p*(2*lower.ops+4*upper.ops+10) ≤ p*70 := Nat.mul_le_mul_left _ (by omega)
  have t : p*(2*c.ops+10+7) ≤ p*37 := Nat.mul_le_mul_left _ (by omega)
  have m := hm 0 (Nat.zero_le _)
  omega

end Fourier.Fmm.Integer.Expression
