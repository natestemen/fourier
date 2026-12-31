import Fourier.StaircaseStripBoxBatch

/-!
# Operating on the ordinary fields inside a strip circuit

A circuit on the common prefix leaves all sampling and arithmetic
wires, as well as both endpoint banks, unchanged.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box.Array
open CliffordT CliffordT.Rotation FiniteExterior Strip

variable {n k : ℕ}

def widen (c : Circuit n) (k : ℕ) := place ⟨Fin.castAdd k,Fin.castAdd_injective _ _⟩ c

theorem widen_length (c : Circuit n) (k : ℕ) : (widen c k).length = c.length := place_length _ _

theorem widen_at (c : Circuit n) (x y : Bits n)
    (h : eval c (EuclideanSpace.basisFun _ ℂ x) = EuclideanSpace.basisFun _ ℂ y) (z : Bits k) :
    eval (widen c k) (EuclideanSpace.basisFun _ ℂ (Fin.append x z)) =
      EuclideanSpace.basisFun _ ℂ (Fin.append y z) := by
  apply place_basis
  · intro i hi
    cases i using Fin.addCases with
    | left i => exact (hi ⟨i,rfl⟩).elim
    | right i => rw [Fin.append_right,Fin.append_right]
  · have e (u : Bits n) : Fin.append u z ∘ Fin.castAdd k = u := funext fun i => Fin.append_left _ _ _
    simpa only [Function.Embedding.coeFn_mk,e] using h

theorem ket_as_basis (x : Bits n) (z : Bool) :
    Digit.ket k x z = EuclideanSpace.basisFun _ ℂ
      (Fin.append (Fin.append x (fun _ : Fin k => false)) (fun _ : Fin 1 => z)) := by
  have f : fresh k x = Fin.append x (fun _ : Fin k => false) := by
    funext i
    cases i using Fin.addCases <;> simp [fresh]
  have j : join (fresh k x) (fun _ => z) =
      Fin.append (fresh k x) (fun _ : Fin 1 => z) := by
    funext i
    cases i using Fin.addCases with
    | left i => exact (join_old _ _ _).trans (Fin.append_left _ _ _).symm
    | right i =>
      have hi : i = 0 := Subsingleton.elim _ _
      rw [hi,Fin.append_right]
      exact join_last _ _
  rw [Digit.ket,j,f,EuclideanSpace.basisFun_apply]

variable {a : Plan} {b r h : ℕ}

def onTape (a : Plan) (b r h : ℕ) (c : Circuit (Tape.front b h a.d)) :
    Circuit (Tape.wires a b r h) :=
  let l := Record.side r a.d
  let bank := widen (widen (widen c 2) l) l
  let body := widen (widen bank (Device.extent a)) (a.d+1)
  widen (widen body (Sample.work a)) 1

theorem onTape_length (c : Circuit (Tape.front b h a.d)) :
    (onTape a b r h c).length = c.length := by
  unfold onTape
  repeat' refine (widen_length _ _).trans ?_
  rfl

theorem onTape_at (c : Circuit (Tape.front b h a.d)) (D : Stock a r) (s : Orientation)
    (p q : Bits b) (u v : Tape.words h a.d)
    (e : eval c (EuclideanSpace.basisFun _ ℂ (Tape.header p u)) =
      EuclideanSpace.basisFun _ ℂ (Tape.header q v)) :
    eval (onTape a b r h c) (Tape.frame D p s u) = Tape.frame D q s v := by
  have start := widen_at c _ _ e (Record.mode s)
  have lo := widen_at _ _ _ start (Boolean.Bank.flatten D.lower)
  have hi := widen_at _ _ _ lo (Boolean.Bank.flatten D.upper)
  have work := widen_at _ _ _ hi (fun _ : Fin (Device.extent a) => false)
  have out := widen_at _ _ _ work (fun _ : Fin (a.d+1) => false)
  have clean := widen_at _ _ _ out (fun _ : Fin (Sample.work a) => false)
  rw [Tape.frame,Tape.frame,Pack.clean,Pack.clean,Device.frame,Device.frame,
    ket_as_basis,ket_as_basis]
  exact widen_at _ _ _ clean (fun _ : Fin 1 => false)

end Fourier.Staircase.Peel.Box.Array
