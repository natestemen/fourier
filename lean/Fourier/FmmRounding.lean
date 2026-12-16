import Fourier.FmmBoxTerm

/-!
# End-to-end signed rounding of the FMM formulas

The ring representation is exact modulo the output width. The
mathematical envelopes turn this into exact signed division, including
at a negative numerator or a nearest-rounding tie. Bounds here are
per actual Boolean tape, and include the complete divider history.
-/

namespace Fourier.Fmm.Integer.Expression
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.RingTape

variable {α : Type} {n k w u : ℕ} {t : Fraction}

theorem signedFit {z : ℤ} (hz : Fits u z) (lt : u < w) : Signed.Fits w z := by
  have e : |z| ≤ (2:ℤ)^u := by rw [←Int.natCast_natAbs]; exact_mod_cast hz
  have h := abs_lt.mp (e.trans_lt (pow_lt_pow_right₀ (by decide) lt))
  exact ⟨h.1.le,h.2⟩

theorem shifted_result {C : Env α n k (w+1)} {s : α → ℤ} {x : Bits n}
    (E : C.Holds x s) {q : Ratio α} (hq : Realizes q s t)
    (ht : Safe u t) (p : ℕ) (enough : u+p < w) :
    let y := (shifted p q).compile C
    Signed.get y.program y.digits x = t.units p := by
  have h₁ : (shifted p q).num.eval s = t.num * 2^p := by
    rw [shifted]; dsimp only; rw [Term.eval_mul,hq.1,Term.eval]
  have h₂ : (shifted p q).den.eval s = (t.den:ℤ) := hq.2
  have fit : Signed.Fits w (t.num * 2^p) :=
    signedFit (ht.1.mul (show Fits p (2^p) by simp [Fits,Int.natAbs_pow])) enough
  have pos : 0 < (t.den:ℤ) := by exact_mod_cast t.pos
  have bound : (t.den:ℤ) < 2^(w+1) := by
    have h : (t.den:ℤ) ≤ 2^u := by exact_mod_cast ht.2
    exact h.trans_lt (pow_lt_pow_right₀ (by decide) (by omega))
  refine ((shifted p q).decoded E (by rwa [h₁]) (by rwa [h₂]) (by rwa [h₂]) ?_).trans ?_
  · rw [h₁,h₂]
    exact signedFit (ht.units p) enough
  · rw [h₁,h₂,Fraction.units]

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y) (b : Band a.d) (z : ℕ)

theorem box_exact {C : Env Field n k (w+1)} {x : Bits n}
    (E : C.Holds x (boxLabels z S b)) (hw : 15*a.W < w) :
    let y := (division b a.p).compile C
    Signed.get y.program y.digits x = logWord S.x S.y a b z := by
  have h : a.p ≤ a.W := by have e := base_le a; unfold base at e; omega
  exact shifted_result E (actual z S b) (box_bound S b z) a.p (by omega)

theorem division_size (b : Band a.d) (w k : ℕ) :
    (division b a.p).last w k ≤ k + 4500*(a.p+1)*w^2 := by
  apply ((division b a.p).charge w k).trans
  have e := formula_price b a.p
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _

def finish (a : Plan) : Ratio Unit := rounded a.B (expTerm a.p (.var ()))

theorem finish_exact {C : Env Unit n k (w+1)} {x : Bits n} {v : ℤ}
    (E : C.Holds x (fun _ => v)) (hv : Fits (base a) v) (hw : 6*a.W < w) :
    let y := (finish a).compile C
    Signed.get y.program y.digits x = round a.B (exponential a.p v) := by
  let c : Fraction := ⟨1,2^(a.B+1),by positivity⟩
  have hb : a.B+1 ≤ a.W := by
    have t := base_le a
    unfold base Plan.p at t
    omega
  have ht : Safe a.W c :=
    ⟨by simp [Fits,c]; exact Nat.one_le_pow _ _ (by decide),Nat.pow_le_pow_right (by decide) hb⟩
  have h := (exp_realizes a.p (.var ()) (fun _ => v)).plus (lit_realizes c _)
  exact shifted_result E h ((safe_exponential a hv).plus ht) a.B (by omega)

theorem finish_size (a : Plan) (w k : ℕ) :
    (finish a).last w k ≤ k + 1500*(a.p+1)*w^2 := by
  apply ((finish a).charge w k).trans
  have e : (finish a).ops ≤ 32*a.p*(0+4)+5 := round_ops a.p a.B (.var ())
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _

end Fourier.Fmm.Integer.Expression
