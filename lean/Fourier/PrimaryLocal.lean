import Fourier.PrimaryPrefix

/-!
# A panel with no trailing spectators in either same-sign kernel

Each kernel runs at the shape reached immediately after its two
physical words. The width and the spacing remain public, including
when the cut shape and the actual length are in superposition.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit Layout Strip
variable {N n k b z l : ℕ}

def localPair (eq : n+k = N) (B : Shape N) (P : Plan N) (fit : P.c = n)
    (xs ys : List ℕ) (b l : ℕ) (pos : 0 < l) (σ : Orientation) :
    (Tableau B → ℂ) → Tableau B → ℂ := by
  subst N
  exact onPrefix B P fit.le xs ys b l pos σ

theorem localPair_exact {B : Shape N} (eq : n+k = N) (P : Plan N) (fit : P.c = n) (pos : 0 < l)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    {xs ys : List ℕ} (hx : xs.sum = P.x) (hy : ys.sum = P.y) {σ : Orientation}
    {v : Tableau B → ℂ} (h : Chain (young B) σ v P.a (xs ++ ys) P.c) :
    localPair eq B P fit xs ys b l pos σ v = young B P.perm v := by
  subst N
  exact onPrefix_exact P fit.le pos sch x y hx hy h

def localKernel (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) :
    EqualKernel P b (Tableau B) :=
  fun A m fit =>
    let Q := exchange A m fit
    localPair (Nat.add_sub_of_le Q.fit) B Q rfl (leftWord A m z) (rightWord A m z)
      b l pos (m.signs z).1

theorem local_correct (B : Shape N) (P : Plan N) (z : ℕ) (pos : 0 < l) (sch : Schedule b) :
    EqualCorrect (young B) z (localKernel B P b z l pos) := by
  intro A m fit v same words
  obtain ⟨x,y⟩ := exchange_caps A m fit
  obtain ⟨hx,hy⟩ := words.sums
  have h := words.second
  rw [← (m.same_iff z).mp same] at h
  apply localPair_exact _ _ _ pos sch x y
  · simp only [exchange,Benes.panelPlan,Plan.x];omega
  · simp only [exchange,Benes.panelPlan,Plan.y];omega
  · simpa only [exchange,Benes.panelPlan,← Nat.add_assoc] using words.first.append h

variable {P : Plan N} {B : Shape N}

def localPanel (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) :=
  circuit (young B) z (dispatch (young B) z (localKernel B P b z l pos))

theorem local_clean (sch : Schedule b) (small : P.x + P.y ≤ b)
    (cut : 0 < z) (pos : 0 < l) (v : Tableau B → ℂ) :
    localPanel B P b z l pos v = put (blank _) (young B P.perm v) :=
  dispatch_clean (young_law _) sch small cut (local_correct _ _ _ pos sch) v

def applyLocal (B : Shape N) (P : Plan N) (b z l : ℕ) (pos : 0 < l) (v : Tableau B → ℂ) :=
  localPanel B P b z l pos v (blank _)

theorem applyLocal_exact (sch : Schedule b) (small : P.x + P.y ≤ b)
    (cut : 0 < z) (pos : 0 < l) (v : Tableau B → ℂ) :
    applyLocal B P b z l pos v = young B P.perm v := by
  rw [applyLocal,local_clean sch small cut,put,if_pos rfl]

end Fourier.Primary
