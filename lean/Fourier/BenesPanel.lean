import Fourier.BenesCount
import Fourier.PanelVerticalCircuit

/-!
# Network actions on compressed signed panels

The active permutation comes from the hit table, with its offset and
both lengths varying coherently. The second Young index is untouched.
Any realization of the stable permutation can be substituted here.
The generic Beneš realization specifies its ideal action separately
from the recursion used to implement the panel gates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Benes
open Young Young.Cut Young.Cut.Panel

variable {n : ℕ}

def Program.onFirst (p : Program n) (z : Label n → ℂ) (l : Label n) :=
  p.young l.1 (fun U => z ⟨l.1,U,l.2.2⟩) l.2.1

theorem Program.first_eq (p : Program n) (z : Label n → ℂ) :
    p.onFirst z = left p.perm z := by
  funext l
  rw [onFirst,young_eq]
  rfl

theorem width_fit (P : Plan n) : P.a + (P.x + P.y) ≤ n := by
  have := P.ab
  have := P.bc
  have := P.fit
  unfold Plan.x Plan.y
  omega

def stable (P : Plan n) := actionAt P.a (width_fit P) (exchange P.x P.y)

theorem stable_perm (P : Plan n) : (stable P).perm = P.perm :=
  (action_exact _ (width_fit P)).1

theorem stable_valid (P : Plan n) :
    (stable P).Within P.a (P.x + P.y) ∧ (stable P).Valid ∧ (stable P).Scheduled :=
  ⟨(action_exact _ (width_fit P)).2.1,(action_exact _ (width_fit P)).2.2,
    action_scheduled _ (width_fit P)⟩

theorem stable_cost (P : Plan n) :
    (stable P).primitives ≤ 3*(P.x+P.y)*Nat.clog 2 (P.x+P.y) :=
  action_primitives _ (width_fit P)

end Fourier.Benes

namespace Fourier.Young.Cut.Panel
open Benes Finset

variable {N n r k : ℕ}

theorem segment_bound (a b : ℕ) : (segment N a b).card ≤ b-a := by
  have h : (segment N a b).card ≤ (Ico a b).card := by
    apply card_le_card_of_injOn (fun i => i.val) _ Fin.val_injective.injOn
    intro i hi
    exact mem_Ico.mpr (mem_filter.mp hi).2
  simpa using h

theorem Plan.active_bound (P : Plan (n+k)) (a : Mask n k) :
    (P.onList (slot a)).x ≤ P.x ∧ (P.onList (slot a)).y ≤ P.y := by
  rw [P.restricted_x,P.restricted_y,mass_image _ (slots_increasing a).injective,
    mass_image _ (slots_increasing a).injective]
  exact ⟨(card_le_card inter_subset_right).trans (segment_bound _ _),
    (card_le_card inter_subset_right).trans (segment_bound _ _)⟩

namespace Colors
variable {ι R S : Type} (F : Colors n k ι) [Fintype ι]
    {L : Fin (n+k) → R} {D : Fin (n+k) → S} {P : Plan (n+k)}
    (G : Bands L P) (u : Reorder L D P.perm)

def network (run : Plan n → Program n) (v : F.Record L → Label n → ℂ) (U : F.Record D) :=
  let T := (F.reindex u).symm U
  ((-1 : ℂ) ^ F.parity G T) • (run (F.activePlan G T)).onFirst (v T)

theorem network_eq (run : Plan n → Program n) (ok : ∀ A, (run A).perm = A.perm) :
    F.network G u run = F.central G u := by
  funext v U
  simp only [network,Program.first_eq,ok,central]

theorem active_bound (T : F.Record L) :
    (F.activePlan G T).x ≤ P.x ∧ (F.activePlan G T).y ≤ P.y := by
  obtain ⟨a,rfl⟩ : ∃ a, T = F.record L a := ⟨_,(F.choose_record L T).symm⟩
  rw [F.active_plan]
  exact P.active_bound a

theorem active_width (X : Series (n+k) r) (Z : Plan r) (T : F.Record X.labels) :
    let A := F.activePlan (X.alignment Z).bands T
    A.x = F.remaining X T Z.X ∧ A.y = F.remaining X T Z.Y ∧
    A.x ≤ (X.physical Z).x ∧ A.y ≤ (X.physical Z).y := by
  obtain ⟨_,hx,hy⟩ := F.panel_cuts X Z T
  refine ⟨?_,?_,F.active_bound _ T⟩
  · simp only [Plan.x,hx,Nat.add_sub_cancel_left]
  · simp only [Plan.y,hy,Nat.add_sub_cancel_left]

end Colors
end Fourier.Young.Cut.Panel
