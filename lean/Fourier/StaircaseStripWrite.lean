import Fourier.StaircaseStripRecord

/-!
# A bank oracle inside the sampling layout

The answer goes in the first wires of the mass bank. The oracle
borrows the sampler's zero tape behind the output digit. The rest of
the mass bank stays zero, with arbitrary basis data on the digit.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Write
open CliffordT CliffordT.Boolean CliffordT.Rotation

variable {b c m u w : ℕ} (d : ℕ) (room : c ≤ u) (fit : w ≤ m)

def wiring : Fin (b+c+w) ↪ Fin (b+m+d+u+1) where
  toFun := Fin.addCases
    (Fin.addCases (fun i : Fin b => (((i.castAdd m).castAdd d).castAdd u).castSucc)
      (fun i : Fin c => (Fin.natAdd (b+m+d) (i.castLE room)).castSucc))
    (fun i : Fin w => (((Fin.natAdd b (i.castLE fit)).castAdd d).castAdd u).castSucc)
  inj' := by
    intro i j eq
    cases i using Fin.addCases <;> cases j using Fin.addCases
    case' left.left i j => cases i using Fin.addCases <;> cases j using Fin.addCases
    case' left.right i j => cases i using Fin.addCases
    case' right.left i j => cases j using Fin.addCases
    all_goals
      simp only [Fin.addCases_left,Fin.addCases_right,Fin.ext_iff,Fin.val_castSucc,Fin.val_castAdd,
        Fin.val_natAdd,Fin.val_castLE] at eq ⊢
      omega

variable {d} (p : Bits b) (v : Bits d) (x y : Bits w)

theorem restrict :
    Column.pad u p (Source.pad fit x) v ∘ wiring d room fit = layout c p x := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    cases j using Fin.addCases with
    | left i =>
      simp only [Function.comp_apply,Column.pad,wiring,Function.Embedding.coeFn_mk,
        Fin.addCases_left,Column.front,Fin.append_left]
      exact (layout_input p x i).symm
    | right i =>
      simp only [Function.comp_apply,Column.pad,wiring,Function.Embedding.coeFn_mk,
        Fin.addCases_left,Fin.addCases_right,Column.back]
      exact (layout_zero p x _ (by simp) (by simp)).symm
  | right i =>
    simp only [Function.comp_apply,Column.pad,wiring,Function.Embedding.coeFn_mk,
      Fin.addCases_right,Column.front,Fin.append_left,Fin.append_right]
    exact (Source.pad_wire fit x i).trans (layout_output p x i).symm

theorem outside :
    SameOutside (wiring d room fit)
      (Column.pad u p (Source.pad fit x) v) (Column.pad u p (Source.pad fit y) v) := by
  intro j out
  by_cases h : ∃ i, Column.field b m d u i = j
  · obtain ⟨i,rfl⟩ := h
    have e : w ≤ i.val := by
      by_contra! lt
      exact out ⟨Fin.natAdd (b+c) ⟨i.val,lt⟩,by simp only [wiring,Column.field,
        Function.Embedding.coeFn_mk,Fin.addCases_right]; rfl⟩
    exact (congrFun (Column.extract p (Source.pad fit x) v) i).trans
      (((Source.pad_outside fit x i e).trans (Source.pad_outside fit y i e).symm).trans
        (congrFun (Column.extract p (Source.pad fit y) v) i).symm)
  · exact Column.outside p _ _ v j h

theorem run (g : Circuit (b+c+w))
    (col : eval g (EuclideanSpace.basisFun _ ℂ (layout c p x)) =
      EuclideanSpace.basisFun _ ℂ (layout c p y)) :
    eval (place (wiring d room fit) g)
      (Digit.ket u (Fin.append (Fin.append p (Source.pad fit x)) v) false) =
      Digit.ket u (Fin.append (Fin.append p (Source.pad fit y)) v) false := by
  simp only [Digit.ket,← EuclideanSpace.basisFun_apply]
  apply place_basis _ g _ _ (outside room fit p v x y)
  rw [restrict,restrict,col]

end Fourier.Staircase.Peel.Write
