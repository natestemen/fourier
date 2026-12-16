import Fourier.BooleanCordic

/-!
# Guard bits for integer vectoring

Use an integer radius that includes one unit per remaining floor shift.
At step i ≥ 1 the inflation factor is bounded by 6 * 2^i / (2^i + 4),
so an initial bound suffices for the entire trajectory. No assumptions
about the sign decisions are made, including at the origin.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Signed

def radius (v : Point) : ℤ := max |v.x| |v.y|

theorem radius_nonneg (v : Point) : 0 ≤ radius v := (abs_nonneg _).trans (le_max_left _ _)

theorem shift_bound (z : ℤ) (d : ℕ) : 2^d * |z / 2^d| ≤ |z| + 2^d := by
  have hp : 0 < (2:ℤ)^d := by positivity
  have e := Int.emod_add_mul_ediv z ((2:ℤ)^d)
  have lo := Int.emod_nonneg z hp.ne'
  have hi := Int.emod_lt_of_pos z hp
  have he : |2^d * (z / 2^d)| = 2^d * |z / 2^d| := by rw [abs_mul,abs_of_pos hp]
  rw [← he,abs_le]
  have := le_abs_self z
  have := neg_le_abs z
  constructor <;> omega

private theorem coord_bound (x y M : ℤ) (d : ℕ) (hx : |x| ≤ M) (hy : |y| ≤ M) :
    2^d * |x + y / 2^d| ≤ (2^d + 1)*M + 2^d ∧
    2^d * |x - y / 2^d| ≤ (2^d + 1)*M + 2^d := by
  have u : 2^d * (|x| + |y / 2^d|) ≤ (2^d + 1)*M + 2^d := by
    have k := mul_le_mul_of_nonneg_left hx (show 0 ≤ (2:ℤ)^d by positivity)
    linarith [shift_bound y d]
  exact ⟨(mul_le_mul_of_nonneg_left (abs_add_le _ _) (by positivity)).trans u,
    (mul_le_mul_of_nonneg_left (abs_sub _ _) (by positivity)).trans u⟩

theorem radius_step (v : Point) (d : ℕ) (c : ℤ) :
    2^d * radius (advance v d c) ≤ (2^d + 1)*radius v + 2^d := by
  have hx : |v.x| ≤ radius v := le_max_left _ _
  have hy : |v.y| ≤ radius v := le_max_right _ _
  obtain ⟨xp,xm⟩ := coord_bound v.x v.y _ d hx hy
  obtain ⟨yp,ym⟩ := coord_bound v.y v.x _ d hy hx
  unfold advance
  split
  · rw [radius,mul_max_of_nonneg _ _ (by positivity)]
    exact max_le xm yp
  · rw [radius,mul_max_of_nonneg _ _ (by positivity)]
    exact max_le xp ym

def prepaid (v : Point) (c : ℕ → ℤ) (r i : ℕ) : ℤ := radius (run v c i) + r - i

theorem prepaid_step (v : Point) (c : ℕ → ℤ) (r i : ℕ) (hi : i < r) :
    2^i * prepaid v c r (i+1) ≤ (2^i + 1) * prepaid v c r i := by
  unfold prepaid
  rw [run]
  push_cast
  have ri : (i:ℤ) ≤ r := by exact_mod_cast hi.le
  linarith [radius_step (run v c i) i (c i)]

private theorem grow (a b M Q : ℤ) (hq : 2 ≤ Q) (ha : 0 ≤ a)
    (step : Q*b ≤ (Q+1)*a) (prev : (Q+4)*a ≤ 6*Q*M) :
    (Q*2+4)*b ≤ 6*(Q*2)*M := by
  apply le_of_mul_le_mul_left _ (by omega : 0 < Q)
  have h1 := mul_le_mul_of_nonneg_left step (by omega : 0 ≤ 2*Q+4)
  have h2 := mul_le_mul_of_nonneg_left prev (by omega : 0 ≤ 2*Q)
  have h3 := mul_nonneg (by omega : 0 ≤ 2*Q-4) ha
  linarith

theorem prepaid_growth (v : Point) (c : ℕ → ℤ) (r i : ℕ) (hi : i ≤ r) (hp : 0 < i) :
    (2^i + 4)*prepaid v c r i ≤ 6*2^i*(radius v + r) := by
  induction i with
  | zero => omega
  | succ i ih =>
    have h := prepaid_step v c r i hi
    by_cases h0 : i = 0
    · subst i
      have hinit : prepaid v c r 0 = radius v + r := by simp [prepaid,run]
      rw [hinit] at h
      norm_num at h ⊢
      linarith
    · have hq : 2 ≤ (2:ℤ)^i := by
        exact le_self_pow₀ (by norm_num) h0
      have ha : 0 ≤ prepaid v c r i := by
        unfold prepaid
        have := radius_nonneg (run v c i)
        omega
      rw [pow_succ]
      exact grow _ _ _ _ hq ha h (ih (by omega) (by omega))

theorem radius_run (v : Point) (c : ℕ → ℤ) (r i : ℕ) (hi : i ≤ r) :
    radius (run v c i) ≤ 6*(radius v + r) := by
  have hv := radius_nonneg v
  by_cases h : i = 0
  · subst i
    rw [run]
    omega
  have h' := prepaid_growth v c r i hi (by omega)
  unfold prepaid at h'
  apply le_of_mul_le_mul_left _ (by positivity : 0 < (2:ℤ)^i)
  have hri := mul_nonneg (by positivity : 0 ≤ (2:ℤ)^i)
    (show 0 ≤ (r:ℤ)-i by omega)
  have hi' : (i:ℤ) ≤ r := by exact_mod_cast hi
  linarith [radius_nonneg (run v c i)]

theorem angle_run (v : Point) (c : ℕ → ℤ) (C : ℤ) (i : ℕ)
    (coeff : ∀ d, d < i → |c d| ≤ C) :
    |(run v c i).a| ≤ |v.a| + i*C := by
  induction i with
  | zero => simp [run]
  | succ i ih =>
    have h := add_le_add (ih (fun d hd => coeff d (by omega))) (coeff i (by omega))
    rw [run,advance]
    push_cast
    split
    · exact (abs_sub _ _).trans (by linarith)
    · exact (abs_add_le _ _).trans (by linarith)

/-- The geometric envelope plus one unit of rounding per stage avoids a
logarithmic count of extra angle bits. -/
theorem angle_geometric (v : Point) (c : ℕ → ℤ) (S : ℤ) (i : ℕ)
    (coeff : ∀ d, d < i → |c d| ≤ S / 2^d + 1) :
    |(run v c i).a| + (2*S) / 2^i ≤ |v.a| + 2*S + i := by
  induction i with
  | zero => simp [run]
  | succ i ih =>
    have prev := ih (fun d hd => coeff d (by omega))
    have cut : 2*S / 2^(i+1) = S / 2^i := by
      rw [pow_succ',← Int.ediv_ediv_of_nonneg (by norm_num : (0:ℤ) ≤ 2),
        Int.mul_ediv_cancel_left _ (by norm_num : (2:ℤ) ≠ 0)]
    have half : 2*(S / 2^i) ≤ (2*S) / 2^i := by
      have hp : 0 < (2:ℤ)^i := by positivity
      rw [Int.le_ediv_iff_mul_le hp,mul_assoc]
      exact mul_le_mul_of_nonneg_left (Int.ediv_mul_le _ hp.ne') (by norm_num)
    have e := coeff i (by omega)
    rw [cut,run,advance]
    push_cast
    split
    · exact add_le_add_left (abs_sub _ _) _ |>.trans (by linarith)
    · exact add_le_add_left (abs_add_le _ _) _ |>.trans (by linarith)

private theorem fits_of_abs {w : ℕ} {x : ℤ} (h : |x| < 2^w) : Fits w x := by
  rw [abs_lt] at h
  exact ⟨h.1.le,h.2⟩

theorem safe {w t : ℕ} {v : Point} {c : ℕ → ℤ} {S : ℤ} {r : ℕ}
    (hs : 0 ≤ S) (coords : 6*(radius v + r) < 2^w)
    (angle : |v.a| + 2*S + r < 2^t) (coeff : ∀ d, d < r → |c d| ≤ S / 2^d + 1)
    (i : ℕ) (hi : i ≤ r) : Safe w t (run v c i) := by
  have h := (radius_run v c r i hi).trans_lt coords
  have a := angle_geometric v c S i fun d hd => coeff d (by omega)
  have z : 0 ≤ 2*S / 2^i := Int.ediv_nonneg (by omega) (by positivity)
  exact ⟨fits_of_abs ((le_max_left _ _).trans_lt h), fits_of_abs ((le_max_right _ _).trans_lt h),
    fits_of_abs (by omega)⟩

variable {n k w t : ℕ} (s : Registers n k w t) (cs : ℕ → Word (t+1) (n+k)) (r : ℕ)

def oracle := (build s cs r).tape.oracle le_rfl (build s cs r).a

def circuit : Circuit (n+size k w t r+(t+1)) := Reversible.lower (oracle s cs r)

theorem gates : (circuit s cs r).length = 2*(s.tape.cost + r*lineCost w t)+(t+1) := by
  rw [circuit,oracle,Program.oracle_gates,build_cost]

theorem basis (v : Bits n) (y : Bits (t+1)) :
    let u := build s cs r
    eval (circuit s cs r) (EuclideanSpace.basisFun _ ℂ (layout (size k w t r) v y)) =
      EuclideanSpace.basisFun _ ℂ (layout (size k w t r) v (u.tape.addAnswer u.a v y)) :=
  Program.oracle_basis _ le_rfl _ _ _

/-- The clean oracle writes the actual integer vectoring angle. The three
checks are on its starting input and the public coefficient envelope. -/
theorem answer (v : Bits n) {S : ℤ} (hs : 0 ≤ S) (coords : 6*(radius (s.point v) + r) < 2^w)
    (angle : |(s.point v).a| + 2*S + r < 2^t)
    (coeff : ∀ d, d < r → |get s.tape (cs d) v| ≤ S / 2^d + 1) :
    val ((build s cs r).tape.answer (build s cs r).a v) =
      (run (s.point v) (fun d => get s.tape (cs d) v) r).a :=
  congrArg Point.a (build_correct _ _ _ _ (safe hs coords angle coeff))

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
