import Fourier.PanelVerticalStrip

/-!
# Prepending the earlier chain to a transposed strip

For either Young basis the incoming old tableau can be fixed at
arbitrary rank. Charge the comparisons with the earlier skew part
once, when adjoining the strip. Nothing depends on its filling.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents DiagramWindow Strip StripSeed SignedInduction TransposeBranch
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Edge

variable {d m n k : ℕ} {D : Shape d} {A : Shape m} {B : Shape n}

def step (D A B : YoungDiagram) : ℂ :=
  cross D.transpose A.transpose B.transpose * (-1 : ℂ) ^ (B.card - A.card).choose 2

def chain (F : ℕ → YoungDiagram) : ℕ → ℂ
  | 0 => 1
  | i+1 => chain F i * step (F 0) (F i) (F (i+1))

theorem chain_sq (F : ℕ → YoungDiagram) (i : ℕ) : chain F i ^ 2 = 1 := by
  induction i with
  | zero => simp [chain]
  | succ i ih =>
    rw [chain,mul_pow,ih,step,mul_pow,cross_sq,← pow_mul,mul_comm _ 2,pow_mul]
    simp

theorem chain_real (F : ℕ → YoungDiagram) (i : ℕ) : conj (chain F i) = chain F i := by
  induction i with
  | zero => simp [chain]
  | succ i ih => simp [chain,step,ih,cross_real]

theorem lift_step (len : n = m+k) (le : d ≤ m)
    (v : Valid .horizontal A.val B.val) (u : Valid .vertical (shape A).val (shape B).val)
    (T : Tableau D) (z : Tableau A → ℂ) (zt : Tableau (shape A) → ℂ) (p : ℂ)
    (old : Based T z) (ih : ∀ X, phase d (tableaux A X) * zt (tableaux A X) = p * z X)
    (U : Tableau B) :
    phase d (tableaux B U) * ColumnInput.extend len u zt (tableaux B U) =
      p * step D.val A.val B.val * ColumnInput.extend len v z U := by
  subst n
  rw [ColumnInput.extend,ColumnInput.extend,← Equiv.sum_comp (tableaux A),
    Finset.mul_sum,Finset.mul_sum]
  refine Finset.sum_congr rfl fun X _ => ?_
  by_cases nz : z X = 0
  · have off : zt (tableaux A X) = 0 := by
      have e := ih X
      rw [nz,mul_zero] at e
      exact (mul_eq_zero.mp e).resolve_left (by
        intro h;have q := phase_mul d (tableaux A X);rw [h,zero_mul] at q;exact zero_ne_one q)
    rw [nz,off,mul_zero,mul_zero,mul_zero,mul_zero]
  by_cases pre : Extends X U
  · have early : Extends (tableaux D T) (tableaux A X) :=
      fun i j e => congrArg Prod.swap (old X nz i j e)
    have later := transposed_pre pre
    rw [phase_split le early later,step,A.property,B.property,Nat.add_sub_cancel_left]
    have a := strip v u X U
    have b := ih X
    calc
      _ = (phase d (tableaux A X) * zt (tableaux A X)) *
            cross D.val.transpose A.val.transpose B.val.transpose *
            (phase m (tableaux B U) * (vector u rfl (tableaux A X) (tableaux B U) : ℂ)) := by
              change phase d (tableaux A X) * cross D.val.transpose A.val.transpose B.val.transpose *
                phase m (tableaux B U) * _ = _
              ring
      _ = _ := by rw [a,b];ring
  · have a : vector v rfl X U = 0 := by_contra fun h => pre (vector_prefix v rfl _ _ h)
    have b : vector u rfl (tableaux A X) (tableaux B U) = 0 :=
      by_contra fun h => pre (reflects_pre (vector_prefix u rfl _ _ h))
    simp only [a,b,Complex.ofReal_zero,mul_zero,zero_mul]

def point (T : Tableau D) : Root := fun a R =>
  if (⟨a,R⟩ : Address) = ⟨d,⟨D,T⟩⟩ then 1 else 0

theorem point_based (T : Tableau D) (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ)
    (base : F 0 = D.val) (le : d ≤ n) :
    Based T (g.chainAmp F i (point T) : Tableau B → ℂ) := by
  intro Y nz
  have ne := right_ne_zero_of_mul nz
  rw [base,D.property,origin_eq _ _ le,point] at ne
  split at ne
  · rename_i e
    have he : take Y le = ⟨D,T⟩ := eq_of_heq (Sigma.mk.inj e).2
    have pre := take_extends Y le
    rw [he] at pre
    exact pre
  · contradiction

def dual (g : Geometry) : Geometry where
  left := g.left.transpose
  right := g.right.transpose
  capacity := g.capacity
  sign e := dualSign (g.sign e)

def transpose (F : ℕ → YoungDiagram) (i : ℕ) := (F i).transpose

end Fourier.Young.Cut.Panel.Gauge
