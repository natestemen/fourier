import Fourier.PanelSeed

/-!
# The virtual seed and its pending color family

Cut one complete normalized strip chain at its initial tableau. Its
actual endpoints determine the pending intervals and their possibly
unequal lengths. No individual filling is assumed to carry a character.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel
open Contents Strip StripSeed DiagramWindow Equiv RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

structure Series (N q : ℕ) where
  g : Geometry
  D : ℕ → YoungDiagram
  valid : ∀ i < q, Valid (g.sign (row i)) (D i) (D (i+1))
  finish : (D q).card = N

namespace Series
variable {N q n k : ℕ} (S : Series N q)

def cut (i : ℕ) := (S.D i).card
def amount (i : ℕ) := S.cut (i+1) - S.cut i
def sign (i : ℕ) := S.g.sign (row i)

theorem mono {i j : ℕ} (ij : i ≤ j) (last : j ≤ q) : S.cut i ≤ S.cut j := by
  induction j,ij using Nat.le_induction with
  | base => exact le_rfl
  | succ j le ih => exact (ih (by omega)).trans (size_le (S.valid j (by omega)).le)

theorem final : S.cut q = N := S.finish

theorem growth (i : Fin q) : S.cut (i.val+1) = S.cut i.val + S.amount i.val :=
  (Nat.add_sub_of_le (S.mono (Nat.le_succ _) i.isLt)).symm

theorem fit (i : Fin q) : S.cut i.val + S.amount i.val ≤ N := by
  rw [← S.growth]
  exact (S.mono i.isLt le_rfl).trans_eq S.final

def interval (i : Fin q) : Interval N (S.amount i.val) :=
  band (S.cut i.val) N (S.amount i.val) (S.fit i)

theorem bounds (i : Fin q) (j : Fin (S.amount i.val)) :
    S.cut i.val ≤ ((S.interval i).slot j).val ∧
      ((S.interval i).slot j).val < S.cut (i.val+1) := by
  rw [S.growth]
  exact ⟨Nat.le_add_right _ _,Nat.add_lt_add_left j.isLt _⟩

theorem contains (i : Fin q) (t : Fin N) (lo : S.cut i.val ≤ t.val)
    (hi : t.val < S.cut (i.val+1)) : ∃ j, (S.interval i).slot j = t := by
  rw [S.growth] at hi
  exact ⟨⟨t.val-S.cut i.val,by omega⟩,Fin.ext (Nat.add_sub_of_le lo)⟩

theorem apart {i r : Fin q} (lt : i < r) (j : Fin (S.amount i.val)) (u : Fin (S.amount r.val)) :
    (S.interval i).slot j < (S.interval r).slot u :=
  ((S.bounds i j).2.trans_le (S.mono (show i.val+1 ≤ r.val from lt) r.isLt.le)).trans_le
    (S.bounds r u).1

theorem locate (t : Fin N) (lo : S.cut 0 ≤ t.val) : ∃ i j, (S.interval i).slot j = t := by
  have aux (r : ℕ) (hr : r ≤ q) (hi : t.val < S.cut r) : ∃ i j, (S.interval i).slot j = t := by
    induction r with
    | zero => omega
    | succ r ih =>
      by_cases lt : t.val < S.cut r
      · exact ih (by omega) lt
      exact ⟨⟨r,hr⟩,S.contains _ t (not_lt.mp lt) hi⟩
  exact aux q le_rfl (t.isLt.trans_eq S.final.symm)

def wave (w : Root) {B : Shape N} (Y : Tableau B) := S.g.chainAmp S.D q w Y

theorem wave_action (i : Fin q) (p : GroupN (S.amount i.val)) (w : Root) (B : Shape N) :
    acts B ((S.interval i).embed p) (S.wave w) =
      ((S.sign i.val).character p : ℂ) • (S.wave w : Tableau B → ℂ) := by
  by_cases tip : B.val = S.D q
  · exact chain_action w S.valid tip i.isLt (S.growth i) (S.fit i) p
  · funext Y
    simp [acts,wave,chainAmp,rowWave_other S.g S.D q _ tip]

def seed (w : Root) (z : SignedInduction.Path N → ℂ) (l : Label N) :=
  z ⟨l.1,l.2.1⟩ * S.wave w l.2.2

theorem seed_right (i : Fin q) (p : GroupN (S.amount i.val)) (w : Root)
    (z : SignedInduction.Path N → ℂ) :
    right ((S.interval i).embed p) (S.seed w z) =
      ((S.sign i.val).character p : ℂ) • S.seed w z := by
  funext l
  rcases l with ⟨B,X,Y⟩
  simp only [right,seed,Pi.smul_apply,smul_eq_mul]
  calc
    _ = z ⟨B,X⟩ * acts B ((S.interval i).embed p) (S.wave w) Y := by
      rw [acts,Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [S.wave_action,Pi.smul_apply,smul_eq_mul]; ring

def top : Shape N := ⟨S.D q,S.finish⟩

theorem seed_inner (w w' : Root) (z z' : SignedInduction.Path N → ℂ) :
    (∑ l, conj (S.seed w z l) * S.seed w' z' l) =
      (∑ X : Tableau S.top, conj (z ⟨S.top,X⟩) * z' ⟨S.top,X⟩) *
      rootDot (S.D 0) w w' := by
  have eq := chain_inner (g := S.g) (F := S.D) (B := S.top) w w' S.valid rfl
  rw [Fintype.sum_sigma,Fintype.sum_eq_single S.top]
  · rw [Fintype.sum_prod_type,← eq,Finset.sum_mul]
    refine Finset.sum_congr rfl fun X _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun Y _ => ?_
    simp only [seed,wave,map_mul]
    ring
  · intro D ne
    have off : D.val ≠ S.D q := fun e => ne (Subtype.ext e)
    simp [seed,wave,chainAmp,rowWave_other S.g S.D q _ off]

variable (V : Series (n+k) q) (start : V.cut 0 = n)

def colors : Colors n k (Fin q) where
  length i := V.amount i.val
  band := V.interval
  late i j := start.ge.trans ((V.mono (Nat.zero_le _) i.isLt.le).trans (V.bounds i j).1)
  separate i r ne j u := by
    rcases lt_or_gt_of_ne ne with lt|gt
    · exact (V.apart lt j u).ne
    · exact (V.apart gt u j).ne'
  cover t h := V.locate t (by rw [start]; exact h)

theorem alternating (negative : ∀ i < q, V.sign i = .vertical)
    (w : Root) (z : SignedInduction.Path (n+k) → ℂ) :
    (V.colors start).Alternating (V.seed w z) := by
  intro i p
  have h := V.seed_right i p w z
  rw [negative i.val i.isLt,Orientation.character] at h
  simpa only [Complex.ofReal_intCast] using h

end Series
end Fourier.Young.Cut.Panel
