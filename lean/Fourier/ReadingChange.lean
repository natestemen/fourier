import Fourier.CarrierYoung
import Fourier.ReadingAssembly

/-!
# Actual slab changes inside an arbitrary chunk copy

The control on the subgroup is fixed by the layout, independent of
the tableaux currently in the other registers. The seed transposition
is a permutation on the whole Fourier output, including other shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Young Layout Carrier.Circuit
variable {n b : ℕ} {X : Type} (A : Shape n)
  {D : Action n X} {J : Tableau A → X → ℂ}

def localAction (D : Action n X) (p : Tag b) : Action (volume A b p.1 p.2) X :=
  fun g => D ((carrier A b p.1 p.2).embed g)

def slabCopy (J : Tableau A → X → ℂ) (v : Registers A b) (p : Tag b)
    (i : Tableau (tile A p)) := J (assemble A (Function.update v p i))

theorem slab_at (v : Registers A b) (p : Tag b) :
    slabCopy A J v p (v p) = J (assemble A v) := by
  simp [slabCopy]

def turn (k : ℕ) (s t : Orientation) : Reindex k Unit :=
  fun μ => Equiv.prodCongr (Equiv.refl Unit) (Equiv.swap (seed s μ) (seed t μ))


private theorem turn_any {k : ℕ} {μ : Shape k} {E : Action k X} {F : Tableau μ → X → ℂ}
    (h : Intertwines E F) (s t : Orientation) :
    change E (turn k s t) (uniform k (put () (F (seed s μ)))) =
      uniform k (put () (F (seed t μ))) := by
  rw [change_basis _ h]
  simp [turn]

theorem character_any {k : ℕ} {μ : Shape k} {E : Action k X} {F : Tableau μ → X → ℂ}
    (h : Intertwines E F) (s : Orientation) (i : ℕ)
    (g : GroupN (length s μ.val i)) :
    E ((run s μ i).embed g) (F (seed s μ)) = (s.character g : ℂ) • F (seed s μ) := by
  rw [h,Fintype.sum_eq_single (seed s μ)]
  · simp [run_character]
  intro j ne
  rw [run_character,if_neg ne,Complex.ofReal_zero,zero_smul]

variable (sch : Schedule b) (fit : n ≤ w b)
include sch fit

theorem local_copy (h : Intertwines D J) (v : Registers A b) (p : Tag b) :
    Intertwines (localAction A D p) (slabCopy A J v p) := by
  have e : slabCopy A J v p = J ∘ (atRegister A v p).fill := by
    funext i
    rw [Function.comp_apply,at_filling A sch fit]
    rfl
  rw [e]
  exact restrict_band (atRegister A v p) h

theorem turn_slab (h : Intertwines D J) (v : Registers A b) (p : Tag b)
    (s t : Orientation) (old : v p = seed s (tile A p)) :
    change (localAction A D p) (turn _ s t) (uniform _ (put () (J (assemble A v)))) =
      uniform _ (put () (J (assemble A (Function.update v p (seed t (tile A p)))))) := by
  rw [← slab_at A (J := J) v p,old]
  exact turn_any (local_copy A sch fit h v p) s t

theorem slab_character (h : Intertwines D J) (v : Registers A b) (p : Tag b)
    (s : Orientation) (old : v p = seed s (tile A p))
    (i : ℕ) (g : GroupN (length s (tile A p).val i)) :
    localAction A D p ((run s (tile A p) i).embed g) (J (assemble A v)) =
      (s.character g : ℂ) • J (assemble A v) := by
  rw [← slab_at A (J := J) v p,old]
  exact character_any (local_copy A sch fit h v p) s i g

omit sch fit in
theorem slab_entries (v : Registers A b) (p : Tag b) (s : Orientation)
    (old : v p = seed s (tile A p)) (i : ℕ)
    (g : GroupN (length s (tile A p).val i)) (T : Tableau A) :
    (representation n).rep A
      ((carrier A b p.1 p.2).embed ((run s (tile A p) i).embed g)) T (assemble A v) =
        if T = assemble A v then s.character g else 0 := by
  have e := filled_character s _ i (atRegister A v p) g T
  rw [← old,at_current] at e
  exact e

end Fourier.Contents.Reading
