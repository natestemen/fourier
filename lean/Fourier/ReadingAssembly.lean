import Fourier.ReadingRegisters

/-!
# A tensor of independently replaceable slab indices

Realization works for arbitrary compositions of refills. The same public
interval implements a subgroup operation for every state of the other slabs.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Layout Band
variable {n b : ℕ} (A : Shape n)

def refillAt {v : Registers A b} {T : Tableau A} (e : Realizes A v T) (p : Tag b) :
    Band (tile A p) A :=
  ofTranslate T (R A p) (C A p) (slot := wire A p) (carrier_pos A p.1 p.2)
    (covers_of_reference _ _ _ (v p) (e p))

theorem refill_spec {v : Registers A b} {T : Tableau A} (e : Realizes A v T)
    (p : Tag b) (Y : Tableau (tile A p)) :
    Realizes A (Function.update v p Y) ((refillAt A e p).fill Y) := by
  intro q i
  by_cases h : q = p
  · subst q
    rw [Function.update_self]
    exact ofTranslate_inside _ _ _ _ _ _ _
  rw [Function.update_of_ne h]
  exact (ofTranslate_outside _ _ _ _ _ _ _ (apart A h i)).trans (e q i)

theorem realize (v : Registers A b) : ∃ T, Realizes A v T := by
  have partial_fill (S : Finset (Tag b)) :
      ∃ T, Realizes A (fun p => if p ∈ S then v p else defaultSeed A b p) T := by
    induction S using Finset.induction_on with
    | empty => simpa using (show ∃ T, Realizes A (defaultSeed A b) T from ⟨_,initial_realizes A⟩)
    | @insert p S _ ih =>
      obtain ⟨T,e⟩ := ih
      refine ⟨(refillAt A e p).fill (v p), ?_⟩
      convert refill_spec A e p (v p) using 1
      funext q
      by_cases h : q = p
      · subst q; simp
      simp [h]
  simpa using partial_fill Finset.univ

def assemble (v : Registers A b) : Tableau A := (realize A v).choose

theorem assemble_spec (v : Registers A b) : Realizes A v (assemble A v) :=
  (realize A v).choose_spec

theorem assemble_injective : Function.Injective (assemble (b := b) A) := by
  intro v u h
  funext p
  apply Tableau.ext
  intro i
  have he := assemble_spec A v p i
  rw [h,assemble_spec A u] at he
  simpa [translate, Prod.ext_iff] using he.symm

def atRegister (v : Registers A b) (p : Tag b) : Band (tile A p) A :=
  refillAt A (assemble_spec A v) p

theorem at_current (v : Registers A b) (p : Tag b) :
    (atRegister A v p).fill (v p) = assemble A v :=
  ofTranslate_reference _ _ _ _ _ _ (assemble_spec A v p)

variable (sch : Schedule b) (fit : n ≤ w b)
include sch fit

theorem realize_unique {v : Registers A b} {T U : Tableau A}
    (e : Realizes A v T) (h : Realizes A v U) : T = U := by
  apply Tableau.ext
  intro i
  obtain ⟨⟨p,k⟩,rfl⟩ := (tiling A sch fit).surjective i
  exact (e p k).trans (h p k).symm

theorem at_filling (v : Registers A b) (p : Tag b) (Y : Tableau (tile A p)) :
    (atRegister A v p).fill Y = assemble A (Function.update v p Y) :=
  realize_unique A sch fit (refill_spec A (assemble_spec A v) p Y) (assemble_spec A _)

theorem assemble_default : assemble A (defaultSeed A b) = index A b :=
  realize_unique A sch fit (assemble_spec A _) (initial_realizes A)

end Fourier.Contents.Reading
