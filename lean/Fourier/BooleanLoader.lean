import Fourier.BooleanBanks
import Fourier.BooleanOpen

/-!
# Loading a bank of rotation controls in a retained-data encoding

A single compiled Boolean table computes all payloads, erasing all of
its intermediate results. The loaded encoding is equivariant for target
flips whenever the lane payload ignores its own rotation target. This
also proves that the very same lookup circuit can be reversed after a
coherent rotation of all the target bits.
-/

namespace Fourier.CliffordT.Boolean

structure Loader (m c k b : ℕ) where
  tape : Program m c
  payload : Fin k → Fin b → Fin (m+c)

namespace Loader
open Reversible
variable {m c k b n : ℕ} {T : Type*} (L : Loader m c k b)
    (E : T × (Fin k → Bits n) ↪ Bits m)

def outputs (u : Fin (k*b)) : Fin (m+c) :=
  let i := finProdFinEquiv.symm u
  L.payload i.1 i.2

def answer (x : Bits m) (i : Fin k) : Bits b := L.tape.values x ∘ L.payload i

def word : Circuit (m+c+k*b) := lower (L.tape.oracle le_rfl L.outputs)

theorem price : L.word.length ≤ 30*c+k*b := L.tape.oracle_gates_le le_rfl L.outputs

def code (E : T × (Fin k → Bits n) ↪ Bits m)
    (c b : ℕ) (f : Bits m → Fin k → Bits b) : T × (Fin k → Bits n) ↪ Bits (m+c+k*b) where
  toFun x := Bank.state c (E x) (f (E x))
  inj' x y e := E.injective (by
    have he := congrArg (fun z => z ∘ front m c (k*b)) e
    simpa only [Bank.state,front_in] using he)

def initial (E : T × (Fin k → Bits n) ↪ Bits m) (c b : ℕ) := code E c b fun _ _ _ => false
def loaded := code E c b L.answer

theorem action (x : T × (Fin k → Bits n)) :
    eval L.word (EuclideanSpace.basisFun _ ℂ (initial E c b x)) =
      EuclideanSpace.basisFun _ ℂ (L.loaded E x) := by
  refine (L.tape.oracle_basis le_rfl L.outputs (E x)
    (Bank.flatten (fun (_ : Fin k) (_ : Fin b) => false))).trans ?_
  have ha : L.tape.addAnswer L.outputs (E x)
      (Bank.flatten (fun (_ : Fin k) (_ : Fin b) => false)) =
      Bank.flatten (L.answer (E x)) := by
    funext i
    simp [Program.addAnswer,Program.answer,Bank.flatten,outputs,answer]
  rw [ha]
  rfl

def port (m c k b : ℕ) (i : Fin k) : Fin b ↪ Fin (m+c+k*b) :=
  ⟨fun j => Fin.natAdd (m+c) (finProdFinEquiv (i,j)),
    fun _ _ e => (Prod.mk.inj (finProdFinEquiv.injective (Fin.natAdd_injective _ _ e))).2⟩

theorem get (x : T × (Fin k → Bits n)) (i : Fin k) (j : Fin b) :
    L.loaded E x (port m c k b i j) = L.answer (E x) i j :=
  Bank.state_right _ _ _ _

def target (c b : ℕ) (w : Fin k ↪ Fin m) : Fin k ↪ Fin (m+c+k*b) :=
  w.trans (front m c (k*b))

theorem disjoint (w : Fin k ↪ Fin m) (i j : Fin k) (p : Fin b) :
    port m c k b i p ≠ target c b w j := by
  intro h
  have e : m+c+(finProdFinEquiv (i,p)).val = (w j).val := congrArg (@Fin.val (m+c+k*b)) h
  omega

theorem flip_layout (i : Fin m) (x : Bits m) (y : Bits b) :
    layout c (flip i x) y = flip (front m c b i) (layout c x y) := by
  funext j
  by_cases hj : j.val < m
  · let t := (⟨j,hj⟩ : Fin m)
    have e : j = front m c b t := Fin.ext rfl
    rw [e,show layout c (flip i x) y (front m c b t) = flip i x t from layout_input _ _ _]
    simp only [flip,(front m c b).injective.eq_iff,
      show layout c x y (front m c b t) = x t from layout_input _ _ _]
  · have he : j ≠ front m c b i := fun eq => hj (by rw [eq]; exact i.isLt)
    rw [flip_other he]
    simp only [layout,dif_neg hj]

theorem equivariant (u : Fin n) (w : Fin k ↪ Fin m)
    (base : ∀ t z i, E (t,Function.update z i (flip u (z i))) = flip (w i) (E (t,z)))
    (f : T → Bits n → Bits b)
    (locality : ∀ t z i, L.answer (E (t,z)) i = f t (z i))
    (stable : ∀ t x, f t (flip u x) = f t x)
    (t : T) (z : Fin k → Bits n) (i : Fin k) :
    L.loaded E (t,Function.update z i (flip u (z i))) =
      flip (target c b w i) (L.loaded E (t,z)) := by
  have e : L.answer (E (t,Function.update z i (flip u (z i)))) = L.answer (E (t,z)) := by
    funext j
    rw [locality,locality]
    by_cases h : j = i
    · subst j; rw [Function.update_self,stable]
    · rw [Function.update_of_ne h]
  change layout c _ (Bank.flatten _) = _
  rw [e,base]
  exact flip_layout _ _ _

end Loader
end Fourier.CliffordT.Boolean
