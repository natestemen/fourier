import Mathlib.Data.Fintype.WithTopBot
import Fourier.ForcedMinor
import Fourier.StrictWindow

/-!
# A signed window on just its free modes

The common occupied block disappears from the determinant. The
basis changes keep the star last and retain the two independent
shuffle signs. The result acts on arbitrary superpositions.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open Exterior Exterior.Split
variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
    {h : ℕ} (d : Data α β) (g : d.DistinctNodes) (f : d.FreeWeights)

abbrev rankedCols : (d.Forced ⊕ WithTop d.Y) ≃ α := d.splitCols g f

def fullIn (h : ℕ) : d.In h ≃ Full (d.rankedCols g f) h where
  toFun P := ⟨P.val,fun w => P.property w.val w.property⟩
  invFun Q := ⟨Q.val,fun a ha => Q.property ⟨a,ha⟩⟩
  left_inv _ := rfl
  right_inv _ := rfl

def fullOut (h : ℕ) : d.Out h ≃ Full (d.splitRows g) h where
  toFun Q := ⟨Q.val,fun w => Q.property (d.wire w) ⟨_,d.wire_eq w⟩⟩
  invFun R := ⟨R.val,by
    rintro b ⟨a,ha⟩
    let w : d.Forced := ⟨a,b,ha⟩
    have e : d.wire w = b := g.injective (Option.some.inj ((d.wire_eq w).symm.trans ha))
    rw [← e]
    exact R.property w⟩
  left_inv _ := rfl
  right_inv _ := rfl

def freeIn (le : Fintype.card d.Forced ≤ h) :
    d.In h ≃ Basis (WithTop d.Y) (h - Fintype.card d.Forced) :=
  (d.fullIn g f h).trans (equiv _ le)

def freeOut (le : Fintype.card d.Forced ≤ h) :
    d.Out h ≃ Basis d.X (h - Fintype.card d.Forced) :=
  (d.fullOut g h).trans (equiv _ le)

def inSign (P : d.In h) := phase (shuffle _ (d.fullIn g f h P))

def outSign (Q : d.Out h) := phase (shuffle _ (d.fullOut g h Q))

variable (V : Matrix d.X (WithTop d.Y) ℂ)
    (blocks : d.particle.submatrix (d.splitRows g) (d.rankedCols g f) =
      Matrix.fromBlocks (1 : Matrix d.Forced d.Forced ℂ) 0 0 V)
    (le : Fintype.card d.Forced ≤ h)

include blocks in
theorem reduced_entry (Q : d.Out h) (P : d.In h) :
    d.block h Q P = d.outSign g Q * (d.inSign g f P *
      compound (h-Fintype.card d.Forced) V (d.freeOut g le Q) (d.freeIn g f le P)) :=
  minor _ _ _ V blocks (d.fullOut g h Q) (d.fullIn g f h P)

def stripInput (u : d.In h → ℂ) :
    Basis (WithTop d.Y) (h-Fintype.card d.Forced) → ℂ :=
  fun i => let P := (d.freeIn g f le).symm i
           d.inSign g f P * u P

include blocks in
theorem reduced (u : d.In h → ℂ) (Q : d.Out h) :
    (d.block h *ᵥ u) Q = d.outSign g Q *
      (compound (h-Fintype.card d.Forced) V *ᵥ d.stripInput g f le u) (d.freeOut g le Q) := by
  simp only [Matrix.mulVec,dotProduct]
  rw [← Equiv.sum_comp (d.freeIn g f le) (fun i =>
    compound (h-Fintype.card d.Forced) V (d.freeOut g le Q) i * d.stripInput g f le u i),
    Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro P _
  simp only [reduced_entry d g f V blocks le,stripInput,Equiv.symm_apply_apply]
  ring

include g f in
theorem residual_cap (P : d.In h) :
    h - Fintype.card d.Forced ≤ Fintype.card d.X := by
  have a := fits _ (d.fullIn g f h P)
  have b := (d.freeIn g f a P).val.card_le_univ
  rw [(d.freeIn g f a P).property] at b
  rw [d.free_card g f]
  exact b.trans_eq (Fintype.card_option (α := d.Y))

end Fourier.SignedWindow.Data
