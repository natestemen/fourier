import Fourier.PanelDestination

/-!
# Distinct virtual chains are orthogonal across panel orders

The geometries may have different row lists. Equal column lengths
identify the pending intervals. Equal signs identify the amplitudes
on a common virtual chain, and any mismatch of virtual prefix shapes
gives disjoint support.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.RectangleSchedule.Geometry
open Contents Edge

theorem row_sign_congr {g h : Geometry} (F : ℕ → YoungDiagram) {q n : ℕ} {B : Shape n}
    (signs : ∀ i < q, g.sign (row i) = h.sign (row i)) (U : Tableau B) :
    g.rowWave F q U = h.rowWave F q U := by
  induction q generalizing n with
  | zero => rw [rowWave,rowWave]
  | succ q ih =>
    rw [rowWave,rowWave,signs q (by omega)]
    by_cases le : (F q).card ≤ n
    · simp only [dif_pos le,ih (fun t ht => signs t (by omega))]
    · rw [dif_neg le,dif_neg le]

end Fourier.RectangleSchedule.Geometry

namespace Fourier.Young.Cut.Panel.Series
open Contents Strip StripSeed Equiv RectangleSchedule.Geometry

variable {N n k q r : ℕ}

private def altAt (a m : ℕ) (fit : a+m ≤ N) (z : Label N → ℂ) :=
  ∀ p : GroupN m, right ((band a N m fit).embed p) z = ((Perm.sign p : ℤ) : ℂ) • z

theorem alt_transport (V W : Series (n+k) q) (start : V.cut 0 = n)
    (sizes : ∀ i ≤ q, V.cut i = W.cut i)
    (neg : ∀ j < q, W.sign j = .vertical)
    (w : Root) (z : SignedInduction.Path (n+k) → ℂ) :
    (V.colors start).Alternating (W.seed w z) := by
  intro i
  have st := (sizes 0 (Nat.zero_le _)).symm.trans start
  have alt : altAt (W.cut i.val) (W.amount i.val) (W.fit i) (W.seed w z) :=
    W.alternating st neg w z i
  have len : V.amount i.val = W.amount i.val := by
    rw [amount,amount,sizes _ i.isLt,sizes _ i.isLt.le]
  change altAt (V.cut i.val) (V.amount i.val) (V.fit i) (W.seed w z)
  convert alt using 1
  · exact sizes _ i.isLt.le

variable (V W : Series N q)

theorem agree_wave (signs : ∀ j < q, V.sign j = W.sign j)
    (same : ∀ i ≤ q, V.D i = W.D i) (w : Root) {B : Shape N} (U : Tableau B) :
    V.wave w U = W.wave w U := by
  unfold wave chainAmp
  rw [same 0 (Nat.zero_le q),wave_congr V.g same,row_sign_congr (g := V.g) (h := W.g) _ signs]

theorem seed_cross (sizes : ∀ i ≤ q, V.cut i = W.cut i)
    (signs : ∀ j < q, V.sign j = W.sign j)
    (w' w : Root) (z' z : SignedInduction.Path N → ℂ) :
    (∑ l, conj (W.seed w' z' l) * V.seed w z l) =
      if ∀ i ≤ q, V.D i = W.D i then
        (∑ U : Tableau V.top, conj (z' ⟨V.top,U⟩) * z ⟨V.top,U⟩) *
          rootDot (V.D 0) w' w
      else 0 := by
  split
  · rename_i same
    have eq : W.seed w' z' = V.seed w' z' := by
      funext l
      rw [seed,seed,V.agree_wave W signs same]
    rw [eq,V.seed_inner]
  · rename_i bad
    apply Finset.sum_eq_zero
    intro l _
    by_contra ne
    have hv : V.g.rowWave V.D q l.2.2 ≠ 0 :=
      left_ne_zero_of_mul (right_ne_zero_of_mul (right_ne_zero_of_mul ne))
    have hw : W.g.rowWave W.D q l.2.2 ≠ 0 :=
      left_ne_zero_of_mul (right_ne_zero_of_mul (show W.seed w' z' l ≠ 0 by
        intro h; apply ne; rw [h,map_zero,zero_mul]))
    rw [← row_sign_congr (g := V.g) (h := W.g) W.D signs] at hw
    exact bad (rowWave_unique sizes _ hv hw)

end Fourier.Young.Cut.Panel.Series
