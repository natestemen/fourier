import Fourier.FmmCatalogSpec
import Fourier.FmmMassRates

/-!
# The installed mass tape is a launch dictionary

Keep the log/moment tape open until the last call that needs the sorted
coordinates and charge signs. One final inverse then clears the entire
dictionary. The record projection works on any embedding into the larger
register used by the particle lanes.
-/

namespace Fourier.Fmm.Integer.MassCircuit
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Shared
variable {a : Plan} {n k h m : ℕ} (I : Input a n k) (H : ℕ)

def install : Circuit (wires I H) :=
  before I H ++ (show Circuit (wires I H) from Final.circuit I H)

def ready (x : Bits n) : Bits (wires I H) :=
  Bank.state (Final.cost a) (Final.input I H x) (Final.entries I H x)

theorem install_eq (x : Bits n) :
    eval (install I H) (EuclideanSpace.basisFun _ ℂ (state I H x (fun _ _ => false))) =
      EuclideanSpace.basisFun _ ℂ (ready I H x) := by
  rw [install,eval_append,prepared]
  exact Final.action I H x

theorem erase_eq (x : Bits n) :
    eval (reverse (install I H)) (EuclideanSpace.basisFun _ ℂ (ready I H x)) =
      EuclideanSpace.basisFun _ ℂ (state I H x (fun _ _ => false)) :=
  undo_action (install_eq I H x)

theorem install_price : (install I H).length ≤ (circuit I H).length := by
  erw [circuit,install,List.length_append,List.length_append,List.length_append]
  exact Nat.le_add_right _ _

def old (e : Fin (wires I H) ↪ Fin m) (j : Fin (n+k)) : Fin m :=
  e ((Final.previous I H j).castLE (by unfold wires; omega))

def fields (e : Fin (wires I H) ↪ Fin m) : Catalog a m 0 H where
  P := .nil
  z := old I H e I.z
  one := old I H e I.one
  coord i := old I H e ∘ I.coord i
  sign i := old I H e (I.charge i (Fin.cast (span_eq a).symm (Fin.last (a.W+1))))
  mass i j := e (Fin.natAdd (Final.inputSize I H+Final.cost a) (finProdFinEquiv (i,j)))

variable {I} {x : Bits n} {y : Bits m} {e : Fin (wires I h) ↪ Fin m}
    (installed : y ∘ e = ready I h x)
include installed

theorem old_eq (j : Fin (n+k)) : y (old I h e j) = I.tape.values x j := by
  refine (congrFun installed _).trans ?_
  exact (layout_input _ (Bank.flatten (Final.entries I h x)) (Final.previous I h j)).trans
    (Final.previous_value I h x j)

theorem mass_eq (i : Fin (2^h)) :
    read (fields I h e).P ((fields I h e).mass i) y = Compare.value (Final.entries I h x i) := by
  apply congrArg Compare.value
  funext j
  exact (congrFun installed _).trans (Bank.state_right _ _ i j)

variable {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    {S : Strict a X Y} {p : Positions S h} (E : I.Encodes p x)
include E

theorem sign_eq (i : Fin (2^h)) :
    y ((fields I h e).sign i) = true ↔ p.charge i < 0 := by
  have hs := Signed.sign ((I.tape.values x ∘ I.charge i) ∘ Fin.cast (span_eq a).symm)
  rw [←Final.charge_exact E]
  exact (congrArg (· = true) (old_eq installed _)).to_iff.trans hs

theorem coord_eq (i : Fin (2^h)) :
    read (fields I h e).P ((fields I h e).coord i) y = p.point i :=
  Eq.trans (congrArg Compare.value (funext fun j => old_eq installed (I.coord i j))) (E.coord i i.isLt)

theorem valid : (fields I h e).Valid S p.pos y := by
  refine ⟨(old_eq installed _).trans E.zero,(old_eq installed _).trans E.one,
    fun i => (coord_eq installed E _).trans (p.active (.inl i)),
    fun j => (coord_eq installed E _).trans (p.active (.inr j)),?_,?_,
    fun i => (mass_eq installed _).trans (Final.row E i),
    fun j => (mass_eq installed _).trans (Final.col E j),
    fun i hi => (mass_eq installed _).trans (Final.padding E i hi)⟩
  · intro i
    exact (sign_eq installed E _).mpr (by simp [p.sign,Evaluator.charge])
  · intro j
    change y ((fields I h e).sign _) = false
    rw [Bool.eq_false_iff]
    intro bad
    have q := (sign_eq installed E _).mp bad
    simp [p.sign,Evaluator.charge] at q

end Fourier.Fmm.Integer.MassCircuit
