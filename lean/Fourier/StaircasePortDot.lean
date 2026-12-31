import Fourier.StaircasePortIdentity
import Fourier.StaircasePortPlace
import Fourier.StaircaseCauchyFormula

/-!
# All signs from three Boolean parities

The first parity is the dot product with ordinary mode weights.
The others recover the free degree and star occupancy directly from
the mask. In particular the degree need not survive a crossing.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Cauchy.Compact Cauchy.Compact.Form Particle

variable {I : Type} {m k : ℕ}

def parity : {n : ℕ} → (Fin n → Form I) → Form I
  | 0, _ => .lit false
  | _+1, f => plus (f 0) (parity (f ∘ Fin.succ))

theorem size (f : Fin m → Form I) (d : ℕ) (b : ∀ i, (f i).gates ≤ d) :
    (parity f).gates ≤ m*(d+1) := by
  induction m with
  | zero => simp [parity,Form.gates]
  | succ m ih =>
    rw [parity,plus,Form.gates,Nat.succ_mul]
    have := ih (f ∘ Fin.succ) (fun _ => b _)
    have := b 0
    omega

theorem xor (b c : Bool) : sign (b ^^ c) = sign b * sign c := by
  cases b <;> cases c <;> simp [sign]

theorem parity_eval (x : I → Bool) (f : Fin m → Form I) :
    sign ((parity f).eval x) = ∏ i, sign ((f i).eval x) := by
  induction m with
  | zero => simp [parity,sign]
  | succ m ih =>
    rw [parity,eval_plus,xor,ih,Fin.prod_univ_succ]
    rfl

variable (occ w z : Fin m → Form I) (v : Form I)

def dot (occ u : Fin m → Form I) := parity (fun i => both (occ i) (u i))

def formula :=
  plus (dot occ w) (both (both v (parity occ)) (plus (.lit true) (dot occ z)))

theorem formula_price (o : ∀ i, (occ i).gates = 0) (p : ∀ i, (w i).gates = 0)
    (s : ∀ i, (z i).gates ≤ 1) (r : v.gates = 0) :
    (formula occ w z v).gates ≤ 6*m+4 := by
  have b : (dot occ w).gates ≤ m*(1+1) :=
    size _ _ (fun i => by simp [both,Form.gates,o,p])
  have d : (dot occ z).gates ≤ m*(2+1) :=
    size _ _ (fun i => by simp [both,Form.gates,o,s])
  have e := size occ 0 (fun i => (o i).le)
  simp only [formula,plus,both,Form.gates,r]
  omega

variable (x : I → Bool) (ρ : Fin k → Fin m)
    (strict : StrictMono ρ) (matchesMask : ∀ i, (occ i).eval x = mask ρ i)

include strict matchesMask in
theorem dot_eval : sign ((dot occ w).eval x) = ∏ j, sign ((w (ρ j)).eval x) := by
  rw [dot,parity_eval]
  symm
  refine Fintype.prod_of_injective ρ strict.injective _ _ ?_ ?_
  · intro i hi
    have off : mask ρ i = false := decide_eq_false hi
    simp [matchesMask,off,sign]
  · intro j
    simp [matchesMask,selected]

include strict matchesMask in
theorem degree :
    sign ((both v (parity occ)).eval x) = (-1:ℂ)^fee (v.eval x) k := by
  rw [eval_both]
  cases e : v.eval x with
  | false => simp [sign,fee]
  | true =>
    have a := dot_eval occ (fun _ => .lit true) x ρ strict matchesMask
    simp only [dot,parity_eval,eval_both,eval_lit,Bool.and_true,Finset.prod_const,
      Finset.card_univ,Fintype.card_fin] at a
    rw [Bool.true_and,parity_eval,a]
    rfl

theorem scale (a b : Bool) (n : ℕ) (h : sign a = (-1:ℂ)^n) :
    sign (a && b) = sign b ^ n := by
  cases b with
  | false => simp [sign]
  | true => rw [Bool.and_true,h]; rfl

include strict matchesMask in
theorem formula_eval :
    sign ((formula occ w z v).eval x) =
      (-1:ℂ)^fee (v.eval x) k *
        ∏ j, (sign ((w (ρ j)).eval x) * sign ((z (ρ j)).eval x) ^ fee (v.eval x) k) := by
  rw [formula,eval_plus,xor,dot_eval occ w x ρ strict matchesMask,eval_both,
    scale _ _ _ (degree occ v x ρ strict matchesMask),eval_plus,xor,eval_lit,
    dot_eval occ z x ρ strict matchesMask,mul_pow,Finset.prod_mul_distrib,Finset.prod_pow]
  change _ * ((-1 : ℂ)^_ * _) = _
  ring

end Fourier.Staircase.Port.Phase
