import Fourier.ColumnUnitary
import Fourier.ColumnFiber

/-!
# Empty incoming corner of a signed column

For an empty right endpoint, the seam begins with the sole empty
tableaux. The initial group column is exactly one, fixing the phase
as well as the norm. All remaining prefix weights are therefore the
canonical signed vectors of the emitted rows.
-/

noncomputable section
open scoped Classical ComplexConjugate Matrix

namespace Fourier.Young.SignedInduction
open Contents Strip StripSeed Triangular PieriDetour

theorem self_entry {m : ℕ} {A : Shape m} (s : Orientation) (V : Tableau A) :
    entry s V V 1 = 1 := by
  have v : Valid s A.val A.val := by
    cases s <;> exact ⟨le_rfl,fun _ _ _ h nh => (nh h).elim⟩
  have norm : normalization A.val A.val = 1 := by
    have hn : (PieriDetour.dimension A.val : ℝ) ≠ 0 :=
      Nat.cast_ne_zero.mpr (tableau_card_pos (⟨A.val,rfl⟩ : Shape A.val.card)).ne'
    simp [normalization,hn]
  have legal : Legal (v.labels (length_eq A A (show m = m+0 from rfl)) ∘ (1 : Equiv.Perm (Fin 0))) :=
    fun i => Fin.elim0 i
  have hu : ordered v (show m = m+0 from rfl) V 1 legal = V :=
    Tableau.ext (fun i => ordered_prefix v _ V 1 legal i i rfl)
  rw [entry_valid v (show m = m+0 from rfl), column, norm, one_smul,
    (representation _).one, Matrix.one_mulVec]
  have e := ordered_coeff v (show m = m+0 from rfl) V 1 legal
  rw [hu] at e
  rw [e]
  cases s <;> simp [Orientation.coeff,H,Triangular.V,root]

theorem empty_entry {m n : ℕ} {A : Shape m} {B : Shape n} (hm : m = 0) (hn : n = 0)
    (s : Orientation) (V : Tableau A) (T : Tableau B) :
    entry s V T 1 = 1 := by
  subst m n
  have eq : A = B :=
    Subtype.ext (YoungDiagram.ext ((Finset.card_eq_zero.mp A.property).trans
      (Finset.card_eq_zero.mp B.property).symm))
  subst B
  rw [show T = V from Tableau.ext fun i => Fin.elim0 i,self_entry]

end Fourier.Young.SignedInduction

namespace Fourier.Young.Cut
open Contents Strip StripSeed

theorem rightAt_mass {N M r : ℕ} {R : Shape M} {B : Shape N} (e : N = M+r)
    {s : Orientation} (v : Valid s R.val B.val) (Q : Tableau R) :
    (∑ Z : Tableau B, conj (rightAt e s Q Z : ℂ) * (rightAt e s Q Z : ℂ)) = 1 := by
  simp only [rightAt, dif_pos v, Complex.conj_ofReal, ← sq, ← Complex.ofReal_pow,
    ← Complex.ofReal_sum,vector_norm,Complex.ofReal_one]

theorem sweepAt_norm {N M r : ℕ} (e : N = M+r) (x : Space M r) :
    (∑ l, conj (sweepAt e x l) * sweepAt e x l) =
      ∑ b, ∑ t, conj (x b t) * x b t := by
  subst N
  exact suffix_parseval _ _

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge
variable {g : Geometry} {r q j : ℕ} (x : g.ColumnStart r q j)
  (signs : g.Opposite r q) (hj : j < q)

def seed : Tableau (x.oldShape 0) := Classical.choice (tableau_nonempty _)

def startVec : ColumnInput (x.oldShape 0) x.live.card :=
  ColumnInput.initial (x.start hj) x.seed 1 (fun _ _ h _ => h)

theorem start_eval (empty : g.right = ⊥) (d : Orientation)
    {D : Shape x.live.card} (T : Tableau D) :
    (x.startVec hj).eval d T = 1 := by
  rw [startVec,ColumnInput.eval_initial,empty_entry (by rw [x.old_empty empty]; rfl)
    (by rw [x.live_empty empty]; rfl), Complex.ofReal_one]

abbrev terminal := Label (x.count r)

def launch (Q : Tableau (x.oldShape r)) : Cut.Space (x.old r).card (g.capacity (col j)) :=
  ((x.path signs hj r le_rfl).input (x.startVec hj)).prepare (x.length_eq signs hj)
    (g.sign (col j)) Q

def output (Q : Tableau (x.oldShape r)) : x.terminal → ℂ :=
  Cut.sweepAt (x.length_eq signs hj) (x.launch signs hj Q)

variable (Q : Tableau (x.oldShape r))

theorem output_norm :
    (∑ l, conj (x.output signs hj Q l) * x.output signs hj Q l) = 1 := by
  unfold output
  rw [Cut.sweepAt_norm]
  exact (x.path signs hj r le_rfl).normalized (x.start hj) x.seed 1
    (fun _ _ h _ => h) _ Q

variable {x} {y : g.ColumnEnd r q j} (eq : Unchanged r (column r j) x y)

include eq in
theorem output_at (empty : g.right = ⊥)
    {B : Shape (x.count r)} (Y Z : Tableau B) (he : x.Reads y Y) :
    x.output signs hj Q ⟨B,Y,Z⟩ =
      (Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
        ((x.path signs hj r le_rfl).emitted Y * columnMap signs hj (Pi.single x 1) y) := by
  have h := sweep signs hj eq (x.startVec hj) Q Y Z he
  dsimp only at h
  rw [start_eval _ _ empty, mul_one] at h
  exact h

theorem emitted_mass (empty : g.right = ⊥) :
    (∑ Y : Tableau (shapeAt eq le_rfl), if x.Reads y Y then
      conj ((x.path signs hj r le_rfl).emitted Y) * (x.path signs hj r le_rfl).emitted Y
      else 0) = 1 := by
  have e := density_sum signs hj eq (fun _ => 1) le_rfl
  have card : Fintype.card (Tableau (shapeAt eq (Nat.zero_le r))) = 1 := by
    obtain ⟨V⟩ := tableau_nonempty (shapeAt eq (Nat.zero_le r))
    refine Fintype.card_eq_one_iff.mpr ⟨V,fun T => Tableau.ext fun i => ?_⟩
    have hi : i.val < x.live.card := i.isLt
    rw [x.live_empty empty] at hi
    exact False.elim (Nat.not_lt_zero _ hi)
  simpa only [density,mul_one,Finset.sum_const,Finset.card_univ,card,one_smul] using e

end Fourier.RectangleSchedule.Geometry.ColumnStart
