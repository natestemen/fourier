import Fourier.StaircaseStripScan

/-!
# A physical tree lookup at every bit of the emitted coordinate

Both scans share the same installed dictionary and the target register.
All operands, including the inactive cases, have public locations.
-/

namespace Fourier.Staircase.Peel.Lookup
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior Fmm

variable {a : Plan} {n h : ℕ} (C : Catalog a n 0 h) (wire : Fin a.d ↪ Fin n)

def base : Scan n 0 a.d a.R (2^h) := ⟨C.P,C.z,C.sign,C.coord,C.mass⟩

def lower (i : Fin a.d) : Word a.d (n+0) :=
  fun j => if j = i then C.z else wire j

def size₁ (a : Plan) (h : ℕ) := Scan.last 0 a.d a.R (2^h)
def size (a : Plan) (h : ℕ) := Scan.last (size₁ a h) a.d a.R (2^h)

theorem ge₁ : 0 ≤ size₁ a h := Nat.zero_le _
theorem ge₂ : size₁ a h ≤ size a h := Scan.ge _ _ _ _

def extended (i : Fin a.d) := (base C).extra (lower C wire i) i.val
def boundWord : Word a.d (n+size₁ a h) := lift (n := n) (ge₁ (a := a) (h := h)) ∘ wire

def left (i : Fin a.d) := (base C).full (lower C wire i) i.val
def parent (i : Fin a.d) := (extended C wire i).full (boundWord (h := h) wire) (i.val+1)

theorem fits (a : Plan) : a.R+a.d ≤ 2*a.R := by unfold Plan.R; omega

def lookup : Tree.Lookup a n a.d (size a h) where
  table i := (parent C wire i).program
  enable _ := lift (ge₁.trans ge₂) C.one
  left i := Operands.pad (lift (ge₁.trans ge₂) C.z) (lift ge₂ ∘ (left C wire i).digits) (fits a)
  parent i := Operands.pad (lift (ge₁.trans ge₂) C.z) (parent C wire i).digits (fits a)

theorem keep₂ (i : Fin a.d) :
    Keeps (left C wire i).program (parent C wire i).program :=
  (extended C wire i).keeps _ _ _

theorem keeps (i : Fin a.d) : Keeps C.P (parent C wire i).program :=
  ((base C).keeps _ _ _).trans (keep₂ C wire i) ge₁

theorem fields (x : Bits n) : C.P.values x = x := by
  have e : C.P = .nil := by cases C.P; rfl
  rw [e]
  rfl

theorem lower_bits (x : Bits n) (hz : C.P.values x C.z = false) (i : Fin a.d) :
    C.P.values x ∘ lower C wire i = Function.update x (wire i) false ∘ wire := by
  funext j
  simp only [Function.comp_apply,lower]
  by_cases e : j = i
  · subst j
    simp [hz]
  · rw [if_neg e,Function.update_of_ne (wire.injective.ne e),fields]

theorem active (x : Bits n) (ho : C.P.values x C.one = true) (i : Fin a.d) :
    ((lookup C wire).table i).values x ((lookup C wire).enable i) = true :=
  ((keeps C wire i).use (ge₁.trans ge₂) x C.one).trans ho

theorem child_val (x : Bits n) (hz : C.P.values x C.z = false) (i : Fin a.d)
    (u : ℕ) (eq : ∑ s, (base C).query (lower C wire i) i.val x s = u) (sm : u < 2^a.R) :
    read ((lookup C wire).table i) ((lookup C wire).left i) x = u := by
  have nz := ((keeps C wire i).use (ge₁.trans ge₂) x C.z).trans hz
  refine (Operands.pad_read (parent C wire i).program _ (lift ge₂ ∘ (left C wire i).digits)
    (fits a) x nz).trans ?_
  refine ((keep₂ C wire i).read ge₂ x (left C wire i).digits).trans ?_
  exact (base C).value _ _ x hz u eq
    (sm.trans_le (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _)))

theorem total_val (x : Bits n) (hz : C.P.values x C.z = false) (i : Fin a.d)
    (u : ℕ) (eq : ∑ s, (base C).query wire (i.val+1) x s = u) (sm : u < 2^a.R) :
    read ((lookup C wire).table i) ((lookup C wire).parent i) x = u := by
  have nz := ((keeps C wire i).use (ge₁.trans ge₂) x C.z).trans hz
  refine (Operands.pad_read (parent C wire i).program _ (parent C wire i).digits
    (fits a) x nz).trans ?_
  have e : (extended C wire i).P.values x (extended C wire i).z = false :=
    (((base C).keeps (lower C wire i) i.val _).use ge₁ x C.z).trans hz
  apply (extended C wire i).value (boundWord (h := h) wire) (i.val+1) x e u _
    (sm.trans_le (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _)))
  have next := (base C).next (lower C wire i) i.val wire (i.val+1) x
  exact (congrArg (fun f : Fin (2^h) → ℕ => ∑ s, f s) next).trans eq

theorem price (a : Plan) (h : ℕ) :
    size a h ≤ 2 * (2^h*(32*(a.R+a.d+1)^2)) := by
  have f : size₁ a h ≤ 0 + _ := Scan.bound _ _ _ _
  have g : size a h ≤ size₁ a h + _ := Scan.bound _ _ _ _
  omega

end Fourier.Staircase.Peel.Lookup
