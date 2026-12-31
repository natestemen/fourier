import Fourier.StaircaseCauchyOverlap

/-!
# The physical square port leaves the last pole unoccupied

The exterior power of the injection into the ordinary labels is
just a relabeling. In particular it contributes no permutation
phase, even at degree zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open Finset
open Fmm.Square.Pulse (atLabel)
variable {I : Type} {l : ℕ}

def occupied (P : Exterior.Basis I l) : Exterior.Basis (Option I) l :=
  ⟨P.val.map ⟨some,fun _ _ => Option.some.inj⟩,by rw [card_map,P.property]⟩

theorem last_empty (P : Exterior.Basis I l) : none ∉ (occupied P).val := by
  simp [occupied]

theorem hit (P : Exterior.Basis I l) (i : I) : some i ∈ (occupied P).val ↔ i ∈ P.val := by
  simp [occupied]

variable [LinearOrder I]

theorem in_order (P : Exterior.Basis I l) :
    Exterior.word (occupied P) = some ∘ Exterior.word P := by
  symm
  apply Finset.orderEmbOfFin_unique
  · intro i
    exact (hit P _).mpr (P.val.orderEmbOfFin_mem P.property i)
  · intro i j h
    exact WithTop.coe_lt_coe.mpr ((P.val.orderEmbOfFin P.property).strictMono h)

private theorem on (P : Exterior.Basis I l) :
    (port I).submatrix (Exterior.word (occupied P)) (Exterior.word P) = 1 := by
  ext i j
  have inj : Function.Injective (Exterior.word P) :=
    (P.val.orderEmbOfFin P.property).injective
  simp only [in_order,Matrix.submatrix_apply,Function.comp_apply,port,atLabel,
    Matrix.of_apply,Matrix.one_apply,Option.some.injEq,inj.eq_iff]

private theorem off (P : Exterior.Basis I l) (Q : Exterior.Basis (Option I) l)
    (h : Q ≠ occupied P) :
    ((port I).submatrix (Exterior.word Q) (Exterior.word P)).det = 0 := by
  have e : ∃ i, Exterior.word Q i ∉ (occupied P).val := by
    by_contra! all
    apply h
    apply Subtype.ext
    apply Finset.eq_of_subset_of_card_le _ (by rw [Q.property,(occupied P).property])
    rw [← Q.val.image_orderEmbOfFin_univ Q.property]
    exact image_subset_iff.mpr (fun i _ => all i)
  obtain ⟨i,hi⟩ := e
  apply Matrix.det_eq_zero_of_row_eq_zero i
  intro j
  have ne : Exterior.word Q i ≠ some (Exterior.word P j) := by
    intro eq
    apply hi
    rw [eq]
    exact (hit P _).mpr (P.val.orderEmbOfFin_mem P.property j)
  simp [port,atLabel,ne]

theorem port_rule :
    compound l (port I) = atLabel (occupied (I := I) (l := l)) := by
  ext Q P
  rw [compound,atLabel,Matrix.of_apply,Matrix.of_apply]
  split
  · next h => rw [h,on,Matrix.det_one]
  · next h => exact off P Q h

end Far
end Fourier.Staircase.Cauchy
