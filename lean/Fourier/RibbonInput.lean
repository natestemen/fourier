import Fourier.RibbonInverse
import Fourier.PanelSpan
import Fourier.SecondaryCharacters
import Fourier.CarrierYoung

/-!
# Arbitrary complex input in a pair of signed strips

Two normalized strip contractions resolve the input into midpoints
and arbitrary lower tableaux. The resolution uses only the two local
characters, including for a zero-width interval.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Young Young.Cut.Panel Young.StripSeed Secondary Strip Carrier.Circuit Equiv
open RectangleSchedule.Geometry
variable {m h k r n : ℕ} {B : Shape n} {d e : Orientation} {z : Tableau B → ℂ}

theorem swap_character (h : SignedAt (young B) m k d z) : Character d m (m+k) z := by
  intro i j lo hi adj
  obtain ⟨fit,h⟩ := h
  let a : Fin k := ⟨i.val-m,by omega⟩
  let b : Fin k := ⟨j.val-m,by omega⟩
  have ne : a ≠ b := by
    intro eq
    have := congrArg Fin.val eq
    dsimp only [a,b] at this
    omega
  have eq : Benes.put m fit (swap a b) = swap i j := by
    rw [Benes.put_swap]
    exact congrArg₂ Equiv.swap (Fin.ext (Nat.add_sub_of_le lo))
      (Fin.ext (Nat.add_sub_of_le (show m ≤ j.val by omega)))
  change young B (swap i j) z = _
  rw [← eq,h]
  cases d <;> simp [Orientation.character,Orientation.phase,Perm.sign_swap ne]

def resolve (a : r = m+h) (b : n = r+k)
    (f : ∀ {K : Shape m}, Tableau K → Mid d e K B r → Tableau B → ℂ)
    (z : Tableau B → ℂ) : Tableau B → ℂ :=
  ∑ R : {R : Shape r // Valid e R.val B.val},
    ∑ K : {K : Shape m // Valid d K.val R.val.val},
      ∑ V : Tableau K.val, pull a K.property (pull b R.property z) V •
        f V ⟨R.val,K.property,R.property⟩

theorem two_pull (a : r = m+h) (b : n = r+k) (first : Character d m r z)
    (second : Character e r n z) :
    z = resolve a b (d := d) (e := e) (fun V R Y => (state a b V R Y : ℂ)) z := by
  refine (pull_sum b z second).trans ?_
  refine Finset.sum_congr rfl fun R _ => ?_
  have one := pull_sum a _ (pull_earlier b R.property z first)
  change insertMap b R.property (pull b R.property z) = _
  conv_lhs => rw [one,map_sum]
  refine Finset.sum_congr rfl fun K _ => ?_
  funext Y
  simp only [insertMap,LinearMap.coe_mk,AddHom.coe_mk,ColumnInput.extend,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul,state,Complex.ofReal_sum,Complex.ofReal_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun V _ => Finset.sum_congr rfl fun W _ => by ring

theorem act_resolve (a : r = m+h) (b : n = r+k) (first : Character d m r z)
    (second : Character e r n z) (p : GroupN n) :
    young B p z = resolve a b (d := d) (e := e)
      (fun V R => young B p (fun Y => (state a b V R Y : ℂ))) z := by
  conv_lhs => rw [two_pull a b first second]
  simp only [resolve,map_sum,map_smul]

end Fourier.DiagramWindow.Ribbon
