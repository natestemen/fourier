import Fourier.StaircaseRoutingCompiled
import Fourier.StaircaseCharges

/-!
# Charging a routed word at the scale of its parent

For ordinary Fourier events the request width is on the square-root
scale. For ordinary exchanges it is on the smaller scale Z. A common
calculation applies to both. The constants below include all names,
the routing trees, and both directions of every reversible gather.
-/

noncomputable section
namespace Fourier.Staircase.Routing
open CliffordT

def scale (c : Call) : ℝ :=
  match c.kind with
  | .fourier => (c.width : ℝ)^(1/2 : ℝ)
  | .exchange => c.Z
  | .perm | .gather => 1

theorem scale_one {c : Call} (hv : c.Valid) : 1 ≤ scale c := by
  unfold scale
  cases c.kind
  · exact Real.one_le_rpow (by exact_mod_cast hv.1) (by norm_num)
  · exact le_rfl
  · exact le_rfl
  · exact Call.Z_one hv

theorem work_eq (c : Call) : c.work = c.width * scale c := by
  unfold scale Call.work
  cases c.kind <;> simp only [mul_one]
  rw [show (3/2:ℝ) = 1 + 1/2 by norm_num,
    Real.rpow_add_of_nonneg (Nat.cast_nonneg _) (by norm_num) (by norm_num),Real.rpow_one]

theorem live_ge {c : Call} (hv : c.Valid) : (c.width : ℝ) ≤ c.live := by
  unfold Call.live
  cases c.kind <;> first | exact le_rfl | exact Call.Z_space hv

def gateRate (K H C : ℕ) : ℝ :=
  (K:ℝ)^2 * H + 2 * (K + (K:ℝ)^2) * (180*C+50000)

def wireRate (K C : ℕ) : ℝ := K + (K:ℝ)*(4*C+1008)

variable {n m r D C s k e K H : ℕ} {c : Call}

/-- The per-event charge includes any workspace incorporated in an
event's operand slots. `controls` counts the untouched input descriptions. -/
structure Sizes (c : Call) (K H C D s k e n g : ℕ) : Prop where
  valid : c.Valid
  bank : (s:ℝ) ≤ K*(c.width:ℝ)
  count : (e:ℝ) ≤ K*(c.width:ℝ)
  request : (k:ℝ) ≤ K*scale c
  controls : (n:ℝ) ≤ c.live*(K*(D:ℝ)^6)
  eventWords : (g:ℝ) ≤ (e:ℝ)*k*(H*(D:ℝ)^7)

theorem charge {g w a : ℕ} (hd : 1 ≤ D) (caps : Sizes c K H C D s k e n a)
    (gate : g ≤ a + 2*(s+e*k)*((180*C+50000)*D^5))
    (wire : w ≤ n + s*((4*C+1008)*D^4)) :
    (g:ℝ) ≤ c.work * (gateRate K H C * (D:ℝ)^7) ∧
    (w:ℝ) ≤ c.live * (wireRate K C * (D:ℝ)^6) := by
  have sw := scale_one caps.valid
  have pos : 0 ≤ scale c := zero_le_one.trans sw
  have le : (c.width:ℝ) ≤ c.work := by
    rw [work_eq]; exact le_mul_of_one_le_right (Nat.cast_nonneg _) sw
  have ek : (e:ℝ)*k ≤ (K:ℝ)^2*c.work := by
    refine (mul_le_mul caps.count caps.request (by positivity) (by positivity)).trans_eq ?_
    rw [work_eq]
    ring
  have sb := caps.bank.trans (mul_le_mul_of_nonneg_left le (Nat.cast_nonneg K))
  have ss := caps.bank.trans (mul_le_mul_of_nonneg_left (live_ge caps.valid) (Nat.cast_nonneg K))
  have hd' : (1:ℝ) ≤ D := by exact_mod_cast hd
  have gd := pow_le_pow_right₀ hd' (by decide : 5 ≤ 7)
  have sd := pow_le_pow_right₀ hd' (by decide : 4 ≤ 6)
  have g' : (g:ℝ) ≤ a + 2*(s+(e:ℝ)*k)*((180*C+50000)*(D:ℝ)^5) := by exact_mod_cast gate
  have w' : (w:ℝ) ≤ n + s*((4*C+1008)*(D:ℝ)^4) := by exact_mod_cast wire
  constructor
  · have extra := mul_le_mul (mul_le_mul_of_nonneg_left (add_le_add sb ek)
        (by norm_num : (0:ℝ) ≤ 2))
      (mul_le_mul_of_nonneg_left gd (by positivity : (0:ℝ) ≤ 180*C+50000))
      (by positivity) (by have := (Nat.cast_nonneg (α := ℝ) _).trans le; positivity)
    refine (g'.trans (add_le_add (caps.eventWords.trans
      (mul_le_mul_of_nonneg_right ek (by positivity))) extra)).trans_eq ?_
    unfold gateRate
    ring
  · have extra := mul_le_mul ss
      (mul_le_mul_of_nonneg_left sd (by positivity : (0:ℝ) ≤ 4*C+1008))
      (by positivity) ((Nat.cast_nonneg _).trans ss)
    refine (w'.trans (add_le_add caps.controls extra)).trans_eq ?_
    unfold wireRate
    ring

variable {u p J t : ℕ} {R : Rates}

/-- Convert physical routing costs to the exact local account used by
the main induction. Generation time is a separate machine obligation. -/
theorem localCost (hk : 0 < k) (hs : k ≤ s) (hm : k ≤ m) (hm' : m ≤ 4*s)
    (hr : r ≤ D) (hd : height s k + 1 ≤ D) (prec : D ≤ J*(sizeBits u+p))
    (ts : List (Batch (n+nameRoom s k D C) m r D C s k))
    (cnt : ts.length = groups s k e) (caps : Sizes c K H C D s k e n (events ts))
    (hg : gateRate K H C * (J:ℝ)^7 ≤ R.gates)
    (hw : wireRate K C * (J:ℝ)^6 ≤ R.space)
    (ht : (t:ℝ) ≤ c.work * (R.time * ((sizeBits u+p : ℕ) : ℝ)^R.degree)) :
    LocalCost R u p c (emit hm hk hs ts).length t
      (n+nameRoom s k D C + tape s D C + m*r) := by
  obtain ⟨g,w⟩ := charge ((Nat.le_add_left _ _).trans hd) caps
    (resources hm hk hs hd ts cnt).1 (wires_bound hk hs hm' hr n C)
  have hpos : 0 ≤ c.work := by
    rw [work_eq]
    exact mul_nonneg (by positivity) (zero_le_one.trans (scale_one caps.valid))
  have spos : 0 ≤ c.live := (Nat.cast_nonneg _).trans (live_ge caps.valid)
  have hprec : (D:ℝ) ≤ J*((sizeBits u+p : ℕ) : ℝ) := by exact_mod_cast prec
  refine ⟨g.trans (mul_le_mul_of_nonneg_left ?_ hpos),ht,
    w.trans (mul_le_mul_of_nonneg_left ?_ spos)⟩
  · refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg D) hprec 7)
      (by unfold gateRate; positivity)).trans ?_
    rw [mul_pow,←mul_assoc]
    exact mul_le_mul_of_nonneg_right hg (by positivity)
  · refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg D) hprec 6)
      (by unfold wireRate; positivity)).trans ?_
    rw [mul_pow,←mul_assoc]
    exact mul_le_mul_of_nonneg_right hw (by positivity)

end Fourier.Staircase.Routing
