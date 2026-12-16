import Fourier.FmmCatalog

/-!
# Correctness of the two masked dictionaries

Only live slots carry mass. The star is disjoint from all ordinary
columns, even when an ordinary column has coordinate zero.
-/

namespace Fourier.Fmm.Catalog
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior
variable {a : Plan} {n k h : ℕ} (C : Catalog a n k h)
    {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (S : Strict a X Y) (pos : X ⊕ Y ↪ Fin (2^h))

structure Valid (x : Bits n) : Prop where
  zero : C.P.values x C.z = false
  one : C.P.values x C.one = true
  rowC : ∀ i, read C.P (C.coord (pos (.inl i))) x = S.x i
  colC : ∀ j, read C.P (C.coord (pos (.inr j))) x = S.y j
  rowS : ∀ i, C.P.values x (C.sign (pos (.inl i))) = true
  colS : ∀ j, C.P.values x (C.sign (pos (.inr j))) = false
  rowM : ∀ i, read C.P (C.mass (pos (.inl i))) x = S.rowWord i
  colM : ∀ j, read C.P (C.mass (pos (.inr j))) x = S.colWord (some j)
  off : ∀ u, u ∉ Set.range pos → read C.P (C.mass u) x = 0

def rowPos : X ↪ Fin (2^(h+1)) :=
  ⟨fun i => raw h (pos (.inl i)),
   fun _ _ e => Sum.inl.inj (pos.injective ((raw _).injective e))⟩

theorem star_ne (u : Fin (2^h)) : star h ≠ raw h u := fun e =>
  u.isLt.ne (congrArg (@Fin.val (2^(h+1))) e.symm)

def colPos : Option Y ↪ Fin (2^(h+1)) where
  toFun j := j.elim (star h) (fun u => raw h (pos (.inr u)))
  inj' i j e := by
    cases i <;> cases j
    · rfl
    · exact (star_ne _ e).elim
    · exact (star_ne _ e.symm).elim
    · exact congrArg some (Sum.inr.inj (pos.injective ((raw _).injective e)))

variable {C S pos} {x : Bits n} (V : C.Valid S pos x)
  (request future : Fin (2^(h+1)) → Word (a.d+1) (n+k))
include V

theorem Valid.rows :
    (C.bank true request future).Packed x (rowPos pos) S.rowLabel S.rowWord := by
  refine ⟨(C.keeps.use C.ge x _).trans V.zero,(C.keeps.use C.ge x _).trans V.one,?_,?_,?_⟩
  · intro i
    refine (C.source x V.zero (pos (.inl i))).trans ?_
    rw [V.rowC]
    rfl
  · intro i
    refine (C.ordinary x V.zero true (pos (.inl i))).trans ?_
    rw [V.rowS,if_pos rfl,V.rowM]
  · intro j off
    by_cases lt : j.val < 2^h
    · let u : Fin (2^h) := ⟨j,lt⟩
      rw [show j = raw h u from Fin.ext rfl] at off ⊢
      refine (C.ordinary x V.zero true u).trans ?_
      by_cases e : u ∈ Set.range pos
      · obtain ⟨i,eq⟩ := e
        rw [←eq] at off ⊢
        cases i with
        | inl i => exact (off ⟨i,rfl⟩).elim
        | inr i => simp [V.colS]
      · simp [V.off u e]
    · exact C.padding x V.zero true j (not_lt.mp lt) (.inl rfl)

theorem Valid.cols :
    (C.bank false request future).Packed x (colPos pos) S.colLabel S.colWord := by
  refine ⟨(C.keeps.use C.ge x _).trans V.zero,(C.keeps.use C.ge x _).trans V.one,?_,?_,?_⟩
  · rintro (_|i)
    · exact C.star_label x V.zero V.one
    refine (C.source x V.zero (pos (.inr i))).trans ?_
    rw [V.colC]
    rfl
  · rintro (_|i)
    · exact C.star_weight x V.zero V.one
    refine (C.ordinary x V.zero false (pos (.inr i))).trans ?_
    rw [V.colS,if_pos rfl,V.colM]
  · intro j off
    by_cases lt : j.val < 2^h
    · let u : Fin (2^h) := ⟨j,lt⟩
      rw [show j = raw h u from Fin.ext rfl] at off ⊢
      refine (C.ordinary x V.zero false u).trans ?_
      by_cases e : u ∈ Set.range pos
      · obtain ⟨i,eq⟩ := e
        rw [←eq] at off ⊢
        cases i with
        | inl i => simp [V.rowS]
        | inr i => exact (off ⟨some i,rfl⟩).elim
      · simp [V.off u e]
    · exact C.padding x V.zero false j (not_lt.mp lt) (.inr fun e => off ⟨none,e.symm⟩)

end Fourier.Fmm.Catalog
