import Fourier.StaircaseStripBoxScan

/-!
# Two XOR oracles on the same tape

Both oracles use the same corner data and workspace. Reverse the roles
of source and destination by changing the wire references on the second
list, with no physical swaps.
-/

namespace Fourier.Staircase.Peel.Box
open CliffordT CliffordT.Boolean

def exchange (n a b k : ℕ) : Fin (n+b+k+a) → Fin (n+a+k+b) :=
  Fin.addCases
    (Fin.addCases
      (Fin.addCases (fun i => ((i.castAdd a).castAdd k).castAdd b)
        (Fin.natAdd (n+a+k)))
      (fun i => (Fin.natAdd (n+a) i).castAdd b))
    (fun i => ((Fin.natAdd n i).castAdd k).castAdd b)

theorem involutive (n a b k : ℕ) :
    Function.LeftInverse (exchange n b a k) (exchange n a b k) := by
  intro i
  cases i using Fin.addCases with
  | right i => simp only [exchange,Fin.addCases_left,Fin.addCases_right]
  | left i =>
    cases i using Fin.addCases with
    | right i => simp only [exchange,Fin.addCases_left,Fin.addCases_right]
    | left i =>
      cases i using Fin.addCases <;> simp only [exchange,Fin.addCases_left,Fin.addCases_right]

def back (n a b k : ℕ) : Fin (n+b+k+a) ↪ Fin (n+a+k+b) :=
  ⟨exchange n a b k,(involutive _ _ _ _).injective⟩

variable {n a b k : ℕ}

theorem first (x : Bits n) (y : Bits b) (i : Fin n) :
    layout k x y ((i.castAdd k).castAdd b) = x i := layout_input x y i

theorem second (x : Bits n) (y : Bits b) (i : Fin k) :
    layout k x y ((Fin.natAdd n i).castAdd b) = false := by
  apply layout_zero <;> simp

theorem last (x : Bits n) (y : Bits b) (i : Fin b) :
    layout k x y (Fin.natAdd (n+k) i) = y i := layout_output x y i

theorem rewire (x : Bits n) (u : Bits a) (v : Bits b) :
    layout k (Fin.append x u) v ∘ back n a b k = layout k (Fin.append x v) u := by
  funext i
  change layout k (Fin.append x u) v (exchange n a b k i) = _
  cases i using Fin.addCases with
  | right i => simp only [exchange,Fin.addCases_right,first,last,Fin.append_right]
  | left i =>
    cases i using Fin.addCases with
    | right i => simp only [exchange,Fin.addCases_left,Fin.addCases_right,second]
    | left i =>
      cases i using Fin.addCases <;>
        simp only [exchange,Fin.addCases_left,Fin.addCases_right,first,last,Fin.append_left,Fin.append_right]

def convert (A : Circuit (n+a+k+b)) (B : Circuit (n+b+k+a)) :=
  A ++ place (back n a b k) B

theorem price (A : Circuit (n+a+k+b)) (B : Circuit (n+b+k+a)) :
    (convert A B).length = A.length + B.length := by rw [convert,List.length_append,place_length]

theorem clear (A : Circuit (n+a+k+b)) (B : Circuit (n+b+k+a)) (x : Bits n) (u : Bits a) (v : Bits b)
    (push : ∀ y, eval A (EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x u) y)) =
      EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x u) (Scan.xs y v)))
    (pull : ∀ y, eval B (EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x v) y)) =
      EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x v) (Scan.xs y u))) :
    eval (convert A B) (EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x u) (fun _ => false))) =
      EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x (fun _ : Fin a => false)) v) := by
  have init : Scan.xs (fun _ => false) v = v := by ext; simp [Scan.xs]
  have endAt : Scan.xs u u = fun _ => false := by ext; simp [Scan.xs]
  rw [convert,eval_append,push,init]
  apply place_basis
  · intro i hi
    exact (hi ⟨exchange n b a k i,involutive n b a k i⟩).elim
  · rw [rewire,rewire,pull,endAt]

end Fourier.Staircase.Peel.Box
