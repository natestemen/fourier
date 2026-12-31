import Fourier.StaircasePortJoin
import Fourier.StaircaseCauchyCompactWrap

/-!
# A single joint oracle for an existing staged circuit

Group the coordinate, phase and temporary registers into one output
of the oracle. Moving parentheses in the register sizes is a cast of
the circuit. It emits no swaps. The distance equality includes any
leakage outside of the legal column space.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Join
open CliffordT CliffordT.Boolean Cauchy Exterior.Batch

variable {n m q r t s : ℕ}

def transport (e : n = m) (G : Circuit n) : Circuit m := e ▸ G

def move (e : n = m) : State n →ₗᵢ[ℂ] State m := by
  subst m
  exact LinearIsometry.id

theorem length (e : n = m) (G : Circuit n) : (transport e G).length = G.length := by
  subst m
  rfl

theorem move_basis (e : n = m) (x : Bits n) (y : Bits m) (h : x = y ∘ Fin.cast e) :
    move e (ket x) = ket y := by
  subst m
  have : x = y := h
  rw [this]
  rfl

theorem distance (e : n = m) (G : Circuit n) (x y : State n) :
    dist (eval (transport e G) (move e x)) (move e y) = dist (eval G x) y := by
  subst m
  rfl

def assoc (q r t s : ℕ) : q+r+t+s = q+(r+t+s) := by omega

theorem append (x : Bits q) (u : Bits r) (v : Bits t) (w : Bits s) :
    Fin.append (Fin.append (Fin.append x u) v) w =
      Fin.append x (Fin.append (Fin.append u v) w) ∘ Fin.cast (assoc q r t s) := by
  have reassoc (a : Bits (r+t)) :
      Fin.append (Fin.append x a) w =
        Fin.append x (Fin.append a w) ∘ Fin.cast (Nat.add_assoc ..) := Fin.append_assoc x a w
  rw [Fin.append_assoc x u v]
  funext i
  cases i using Fin.addCases with
  | left i =>
    rw [Fin.append_left,Function.comp_apply]
    exact (Fin.append_left (Fin.append x (Fin.append u v)) w (i.cast (Nat.add_assoc ..))).symm.trans
      (congrFun (reassoc (Fin.append u v)) ((i.cast (Nat.add_assoc ..)).castAdd s))
  | right i =>
    rw [Fin.append_right]
    refine ((Fin.append_right (Fin.append x (Fin.append u v)) w i).symm.trans
      (congrFun (reassoc (Fin.append u v)) (Fin.natAdd (q+(r+t)) i))).trans ?_
    simp only [Function.comp_apply]
    exact congrArg _ (Fin.ext (by simp [add_assoc]))

theorem pad (x : Bits q) :
    Source.pad (Nat.le_add_right q s) x = Fin.append x (fun _ => false) := by
  funext j
  cases j using Fin.addCases <;> simp [Source.pad]

def attach (u : Bits r) (v : Bits t) (s : ℕ) :
    State q →ₗᵢ[ℂ] State (q+r+t+s) :=
  (Source.embed (Nat.le_add_right _ _)).comp
    ((Control.embed v _).comp (Control.embed u _))

theorem attach_at (u : Bits r) (v : Bits t) (s : ℕ) (x : Bits q) :
    attach u v s (ket x) =
      ket (Source.pad (Nat.le_add_right (q+r+t) s) (Fin.append (Fin.append x u) v)) := by
  rw [attach,LinearIsometry.coe_comp,LinearIsometry.coe_comp,Function.comp_apply,
    Function.comp_apply,Control.basis,Control.basis]
  exact Source.embed_basis _ _

theorem moved (u : Bits r) (v : Bits t) (s : ℕ) (x : State q) :
    move (assoc q r t s) (attach u v s x) =
      Control.embed (Fin.append (Fin.append u v) (fun _ : Fin s => false)) q x := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← ket,attach_at,Control.basis,pad,move_basis _ _ _ (append _ _ _ _)]

end Fourier.Staircase.Port.Join
