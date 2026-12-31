import Fourier.StaircaseStripSample
import Fourier.PlacedColumn

/-!
# Exact loads on a contiguous field of a digit register

The embedding leaves an arbitrary prefix, the sampled coordinate, all
arithmetic scratch, and the final target wire unchanged.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Column
open CliffordT CliffordT.Digit CliffordT.Rotation

variable {b m d u : ℕ}

def pad (u : ℕ) (p : Bits b) (x : Bits m) (v : Bits d) :=
  join (fresh u (Fin.append (Fin.append p x) v)) (fun _ => false)

def field (b m d u : ℕ) : Fin m ↪ Fin (b+m+d+u+1) where
  toFun i := (((Fin.natAdd b i).castAdd d).castAdd u).castSucc
  inj' i j he := Fin.ext (by simpa using congrArg Fin.val he)

theorem front (x : Bits b) (i : Fin b) :
    join (fresh u x) (fun _ => false) (i.castAdd u).castSucc = x i := by
  rw [join_old]
  simp [fresh]

theorem back (x : Bits b) (i : Fin u) :
    join (fresh u x) (fun _ => false) (Fin.natAdd b i).castSucc = false := by
  rw [join_old]
  simp [fresh]

theorem extract (p : Bits b) (x : Bits m) (v : Bits d) :
    pad u p x v ∘ field b m d u = x := by
  funext i
  simp only [Function.comp_apply,pad,field,Function.Embedding.coeFn_mk,front,
    Fin.append_left,Fin.append_right]

theorem outside (p : Bits b) (x y : Bits m) (v : Bits d) :
    SameOutside (field b m d u) (pad u p x v) (pad u p y v) := by
  intro j out
  cases j using Fin.lastCases with
  | last => simp [pad]
  | cast j =>
    cases j using Fin.addCases with
    | right i => simp only [pad,back]
    | left i =>
      cases i using Fin.addCases with
      | right i => simp only [pad,front,Fin.append_right]
      | left j =>
        cases j using Fin.addCases with
        | left i => simp only [pad,front,Fin.append_left]
        | right i => exact (out ⟨i,rfl⟩).elim

theorem placed (g : Circuit m) (p : Bits b) (x y : Bits m) (v : Bits d)
    (col : eval g (EuclideanSpace.basisFun _ ℂ x) = EuclideanSpace.basisFun _ ℂ y) :
    eval (place (field b m d u) g) (ket u (Fin.append (Fin.append p x) v) false) =
      ket u (Fin.append (Fin.append p y) v) false := by
  simp only [ket,← EuclideanSpace.basisFun_apply]
  apply place_basis _ _ (pad u p x v) (pad u p y v) (outside _ _ _ _)
  rw [extract,extract,col]

end Fourier.Staircase.Peel.Column
