import Fourier.PanelCircuit
import Fourier.TransposeBranch

/-!
# The tableau transpose gauge on an arbitrary suffix

The sign is the product of one minus sign per lexicographic inversion
of the actual boxes. The old prefix does not enter this product.
An adjacent exchange within the suffix reverses the sign.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents Equiv YoungDiagram

variable {n : ℕ} {B : Shape n}

def compareBox (x y : Cell) : ℂ :=
  if y.1 < x.1 ∨ y.1 = x.1 ∧ y.2 < x.2 then -1 else 1

theorem compare_sq (x y : Cell) : compareBox x y ^ 2 = 1 := by
  unfold compareBox
  split <;> norm_num

theorem compare_flip (x y : Cell) (ne : x ≠ y) :
    compareBox x y * compareBox y x = -1 := by
  have : x.1 ≠ y.1 ∨ x.2 ≠ y.2 := by
    by_contra! e
    exact ne (Prod.ext e.1 e.2)
  unfold compareBox
  split_ifs <;> first | norm_num <;> done | omega

def factor (d : ℕ) (X : Tableau B) (a b : Fin n) :=
  if d ≤ a.val ∧ a < b then compareBox (X.box a) (X.box b) else 1

def phase (d : ℕ) (X : Tableau B) : ℂ := ∏ a, ∏ b, factor d X a b

theorem phase_sq (d : ℕ) (X : Tableau B) : phase d X ^ 2 = 1 := by
  simp only [phase,← Finset.prod_pow]
  refine Finset.prod_congr rfl (g := fun _ => (1 : ℂ)) ?_ |>.trans (Finset.prod_const_one)
  intro i _
  refine Finset.prod_eq_one fun j _ => ?_
  unfold factor
  split <;> simp [compare_sq]

theorem phase_mul (d : ℕ) (X : Tableau B) : phase d X * phase d X = 1 := by
  rw [← sq,phase_sq]

theorem phase_real (d : ℕ) (X : Tableau B) : conj (phase d X) = phase d X := by
  simp only [phase,map_prod]
  refine Finset.prod_congr rfl fun i _ => Finset.prod_congr rfl fun j _ => ?_
  unfold factor compareBox
  split_ifs <;> simp

theorem phase_swap (d : ℕ) (X Y : Tableau B) (i j : Fin n) (adj : i.val+1 = j.val)
    (lo : d ≤ i.val) (move : ∀ k, X.box k = Y.box (swap i j k)) :
    phase d X = -phase d Y := by
  let f := swap i j
  let a := compareBox (X.box i) (X.box j)
  let b := compareBox (X.box j) (X.box i)
  have ne : i ≠ j := by omega
  have step (s t : Fin n) :
      factor d X s t = factor d Y (f s) (f t) *
        (if s = i then if t = j then a else 1 else 1) *
        (if s = j then if t = i then b else 1 else 1) := by
    have e (u : Fin n) : Y.box (f u) = X.box u := (move u).symm
    by_cases st : s = i ∧ t = j
    · obtain ⟨rfl,rfl⟩ := st
      simp only [factor,e]
      simp only [f,swap_apply_left,swap_apply_right,if_true,if_neg ne]
      rw [if_pos (by omega),if_neg (by omega),one_mul,mul_one]
    by_cases ts : s = j ∧ t = i
    · obtain ⟨rfl,rfl⟩ := ts
      simp only [factor,e]
      simp only [f,swap_apply_left,swap_apply_right,if_true,if_neg ne.symm]
      rw [if_neg (by omega),if_pos (by omega),mul_one]
      exact (compare_sq _ _).symm.trans (sq _)
    have eq : d ≤ s.val ∧ s < t ↔ d ≤ (f s).val ∧ f s < f t := by
      simp only [f,swap_apply_def]
      split_ifs <;> omega
    simp only [factor,← eq,e]
    split_ifs <;> simp_all
  have q := compare_flip _ _ (X.box_injective.ne ne)
  unfold phase
  simp_rw [step,Finset.prod_mul_distrib]
  have rep : (∏ s, ∏ t, factor d Y (f s) (f t)) = ∏ s, ∏ t, factor d Y s t := by
    exact (Finset.prod_congr rfl (fun s _ => Equiv.prod_comp f (factor d Y (f s)))).trans
      (Equiv.prod_comp f (fun s => ∏ t, factor d Y s t))
  rw [rep,mul_assoc]
  have delta (a : ℂ) (i j : Fin n) :
      (∏ s : Fin n, ∏ t : Fin n, if s = i then if t = j then a else 1 else 1) = a := by
    rw [Fintype.prod_eq_single i]
    · simp
    · intro s hs
      simp [hs]
  rw [delta,delta,show a * b = -1 from q,mul_neg_one]

end Fourier.Young.Cut.Panel.Gauge
