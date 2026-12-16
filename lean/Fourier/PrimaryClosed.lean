import Fourier.PrimaryVertical
import Fourier.PrimaryExterior
import Fourier.PrimaryCalls

/-!
# Complete ideal primary panel

Every encounter uses either the opposite-sign ribbon program or
the rounded virtual suffix with two explicit tableau gauges in the
vertical branch. The entire primary bank is returned to blank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit Layout Strip
variable {N b z l : ℕ} {P : Plan N} {B : Shape N}

def sameBranch (B : Shape N) (P : Plan N) (xs ys : List ℕ) (b l : ℕ)
    (pos : 0 < l) (σ : Orientation) : (Tableau B → ℂ) → Tableau B → ℂ :=
  match σ with
  | .horizontal => hh B P xs ys b l pos
  | .vertical => vv B P xs ys b l pos

theorem sameBranch_exact (P : Plan N) (pos : 0 < l) (sch : Schedule b)
    (x : P.x ≤ w b) (y : P.y ≤ w b) {xs ys : List ℕ}
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} {σ : Orientation} (h : Chain (young B) σ u P.a (xs ++ ys) P.c) :
    sameBranch B P xs ys b l pos σ u = young B P.perm u := by
  cases σ
  · exact vv_exact B P pos sch x y hx hy h
  · exact hh_exact B P pos sch x y hx hy h

def virtualKernel (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) :
    EqualKernel P b (Tableau B) :=
  fun A m fit => sameBranch B (exchange A m fit) (leftWord A m z) (rightWord A m z)
    b l pos (m.signs z).1

theorem virtual_correct (B : Shape N) (P : Plan N) (z : ℕ) (pos : 0 < l) (sch : Schedule b) :
    EqualCorrect (young B) z (virtualKernel B P b z l pos) := by
  intro A m fit v same words
  obtain ⟨x,y⟩ := exchange_caps A m fit
  obtain ⟨hx,hy⟩ := words.sums
  have h := words.second
  rw [← (m.same_iff z).mp same] at h
  apply sameBranch_exact _ pos sch x y
  · simp only [exchange,Benes.panelPlan,Plan.x];omega
  · simp only [exchange,Benes.panelPlan,Plan.y];omega
  · simpa only [exchange,Benes.panelPlan,← Nat.add_assoc] using words.first.append h

def panel (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) :=
  circuit (young B) z (useExterior B z (virtualKernel B P b z l pos))

theorem panel_clean (sch : Schedule b) (small : P.x + P.y ≤ b)
    (cut : 0 < z) (pos : 0 < l) (v : Tableau B → ℂ) :
    panel B P b z l pos v = put (blank _) (young B P.perm v) :=
  exterior_clean B sch small cut (virtual_correct _ _ _ pos sch) v

def applyPanel (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) (v : Tableau B → ℂ) :=
  panel B P b z l pos v (blank _)

theorem applyPanel_exact (sch : Schedule b) (small : P.x + P.y ≤ b)
    (cut : 0 < z) (pos : 0 < l) (v : Tableau B → ℂ) :
    applyPanel B P b z l pos v = young B P.perm v := by
  rw [applyPanel,panel_clean sch small cut,put,if_pos rfl]

end Fourier.Primary
