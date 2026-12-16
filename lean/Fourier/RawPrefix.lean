import Fourier.InputTableau
import Fourier.TableauCuts

/-!
# Prefix rows before the chronology test

A tableau prefix which lies between two diagrams differing by a vertical
strip has only one possible change in each row. Testing membership of
the changed cell recovers the row length. This gives the raw moving
lists directly from the physical tableaux, without a chronology witness.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.RawPrefix
open Contents Young.StripSeed Boundary Strip Equiv Triangular Exterior YoungDiagram
open Boundary.Nodes.Window OutputStrip

variable {s : Orientation} {R S A B : YoungDiagram} {k h t u : ℕ}

theorem orient_mono (s : Orientation) (le : A ≤ B) : orient s A ≤ orient s B := by
  cases s
  · exact YoungDiagram.transpose_mono le
  · exact le

private theorem bounds {m n : ℕ} {κ : Shape m} {ν : Shape n}
    {T : Tableau κ} {U : Tableau ν} (pre : Extends T U) (le : m ≤ n)
    (eq : U.initial (m+u) = (A : Set Cell)) (s : Orientation) (i : ℕ) :
    (orient s κ.val).rowLen i ≤ (orient s A).rowLen i ∧
      (orient s A).rowLen i ≤ (orient s ν.val).rowLen i := by
  have lo : κ.val ≤ A := by
    intro d hd
    obtain ⟨j,rfl⟩ := (T.mem_iff _).mp hd
    change T.box j ∈ (A : Set Cell)
    rw [← eq]
    exact ⟨⟨j.val,by omega⟩,show j.val < m+u by omega,pre _ j rfl⟩
  have hi : A ≤ ν.val := by
    intro d hd
    change d ∈ (A : Set Cell) at hd
    rw [← eq] at hd
    obtain ⟨j,_,rfl⟩ := hd
    exact (U.val j).property
  exact ⟨contained.mp (orient_mono s lo) i,contained.mp (orient_mono s hi) i⟩

theorem row_test {n : ℕ} {ν : Shape n} {U : Tableau ν}
    (eq : U.initial u = (A : Set Cell)) (s : Orientation) (i j : ℕ) (l : Fin n)
    (box_eq : U.box l = physicalCell s (i,j)) :
    j < (orient s A).rowLen i ↔ l.val < u := by
  have mem : physicalCell s (i,j) ∈ A.cells ↔ (i,j) ∈ (orient s A).cells := by
    simpa only [orient_twice] using cell_mem s (orient s A) (i,j)
  rw [← mem_iff_lt_rowLen, ← mem_cells, ← mem, ← box_eq, mem_cells]
  change U.box l ∈ (A : Set Cell) ↔ _
  rw [← eq]
  constructor
  · rintro ⟨r,hr,he⟩
    exact U.box_injective he ▸ hr
  · exact fun hl => ⟨l,hl,rfl⟩

variable (c : Compatible (orient s R) (orient s S)) (Q : (nodes c).table.normalized.Out h)
  (τ : Perm (Fin h)) (P : (nodes c).table.normalized.In h) (σ : Perm (Fin h))

theorem emitted_row (T : Tableau (base S))
    (l : Legal ((nodes c).table.normalized.rows Q ∘ τ))
    (eq : (extension c Q T τ l).initial (S.card+t) = (B : Set Cell))
    (r : Fin ((orient s R).card+(orient s S).card+1)) :
    ((orient s B).rowLen r.val : ℤ) = (selected Q τ P σ).emitted t r := by
  let w := selected Q τ P σ
  have b := bounds (extension_prefix c Q T τ l) (Nat.le_add_right S.card h) eq s r.val
  have final : orient s (target c Q).val = (outgoing c h Q).val :=
    orient_twice _ _
  change (orient s S).rowLen r.val ≤ (orient s B).rowLen r.val ∧ _ at b
  rw [final] at b
  have gap := peak_gap c (unpack c true Q) r.val
  change (outgoing c h Q).val.rowLen r.val = (orient s S).rowLen r.val +
    (if r.val ∈ (unpack c true Q).val then 1 else 0) at gap
  simp only [← selected_past c Q τ P σ r] at gap
  change ((orient s B).rowLen r.val : ℤ) =
    ((orient s S).rowLen r.val : ℤ) - r.val + (if w.Past t ((nodes c).x r) then 1 else 0) + r.val
  by_cases occurs : w.Past h ((nodes c).x r)
  · rw [if_pos occurs] at gap
    obtain ⟨a,_,ha⟩ := occurs
    have row : key c (reorder Q.val τ a) = r.val :=
      congrArg Fin.val ((nodes c).xd.injective ha)
    have box_eq := extension_box c Q T τ l a
    rw [box, row] at box_eq
    have cut := row_test eq s _ _ _ box_eq
    simp only [Nat.add_lt_add_iff_left] at cut
    simp only [← ha, w.past_selected]
    split <;> omega
  · rw [if_neg occurs] at gap
    have hn : ¬w.Past t ((nodes c).x r) :=
      fun ⟨a,_,ha⟩ => occurs ⟨a,a.isLt,ha⟩
    rw [if_neg hn]
    omega

section Input

open InputStrip

variable (len : R.card = (lower c P).card + k) (p : Placement k h) (ρ : Perm (Fin k))
    (V : Tableau (base (lower c P))) (l : Legal ((InputStrip.valid c P).labels len ∘ ρ))

theorem old_row
    (eq : (InputStrip.extension c P len V ρ l).initial ((lower c P).card+p.count t) = (A : Set Cell))
    (i : Fin ((orient s R).card+(orient s S).card)) :
    ((orient s A).rowLen i.val : ℤ) = (selected Q τ P (p.perm ρ)).old t i := by
  let w := selected Q τ P (p.perm ρ)
  let K := lower c P
  have pre := InputStrip.extension_prefix c P len V ρ l
  have b := bounds pre (show (lower c P).card ≤ R.card by omega) eq s i.val
  change (orient s K).rowLen i.val ≤ (orient s A).rowLen i.val ∧
    (orient s A).rowLen i.val ≤ (orient s R).rowLen i.val at b
  have gap := valley_gap c (unpack c false P) i.val
  change (orient s R).rowLen i.val = (incoming c h P).val.rowLen i.val +
    (if i.val+1 ∈ (unpack c false P).val then 1 else 0) at gap
  rw [← orient_lower] at gap
  simp only [← selected_remaining c Q τ P (p.perm ρ) i] at gap
  change ((orient s A).rowLen i.val : ℤ) =
    ((orient s R).rowLen i.val : ℤ) - i.val - 1 -
      (if w.Remaining t ((nodes c).y i) then 1 else 0) + i.val + 1
  by_cases occurs : w.Remaining 0 ((nodes c).y i)
  · rw [if_pos occurs] at gap
    change (orient s R).rowLen i.val = (orient s K).rowLen i.val + 1 at gap
    obtain ⟨a,_,ha⟩ := occurs
    obtain ⟨j,rfl,hj⟩ := (active_iff c P len p ρ a _).mpr
      ((selected_p Q τ P (p.perm ρ) a _).mp ha)
    have box_eq := InputStrip.extension_box c P len V ρ l j
    have he := row_box c P len ρ j i hj gap.symm
    have cut := row_test eq s _ _ _ (box_eq.trans he)
    simp only [Nat.add_lt_add_iff_left, ← p.slot_lt_iff] at cut
    change (orient s K).rowLen i.val < (orient s A).rowLen i.val ↔ (p.slot j).val < t at cut
    simp only [w.remaining_selected ha]
    split <;> omega
  · rw [if_neg occurs] at gap
    have hn : ¬w.Remaining t ((nodes c).y i) :=
      fun ⟨a,_,ha⟩ => occurs ⟨a,Nat.zero_le _,ha⟩
    rw [if_neg hn]
    change (orient s R).rowLen i.val = (orient s K).rowLen i.val + 0 at gap
    omega

variable (T : Tableau (base S)) (out : Legal ((nodes c).table.normalized.rows Q ∘ τ))

/-- A physical strip at a single cut implies both interlacing
inequalities in the raw, unconditioned lists at that cut. -/
theorem horizontal
    (eqA : (InputStrip.extension c P len V ρ l).initial ((lower c P).card+p.count t) = (A : Set Cell))
    (eqB : (OutputStrip.extension c Q T τ out).initial (S.card+t) = (B : Set Cell))
    (v : Valid s A B) : (selected Q τ P (p.perm ρ)).Horizontal t := by
  intro i
  have vi := DiagramWindow.horizontal_iff.mp (oriented_horizontal.mp v) i.val
  rw [← old_row c Q τ P len p ρ V l eqA,
    ← emitted_row c Q τ P (p.perm ρ) T out eqB,
    ← emitted_row c Q τ P (p.perm ρ) T out eqB]
  exact ⟨Nat.cast_le.mpr vi.1,Nat.cast_le.mpr vi.2⟩

theorem chronology_of_initial
    (all : ∀ t : ℕ, t ≤ h → ∃ A B : YoungDiagram,
      (InputStrip.extension c P len V ρ l).initial ((lower c P).card+p.count t) = (A : Set Cell) ∧
      (OutputStrip.extension c Q T τ out).initial (S.card+t) = (B : Set Cell) ∧ Valid s A B) :
    (selected Q τ P (p.perm ρ)).Chronology := by
  apply (selected Q τ P (p.perm ρ)).chronology_iff.mpr
  intro t ht
  obtain ⟨A,B,eqA,eqB,v⟩ := all t ht
  exact horizontal c Q τ P len p ρ V l T out eqA eqB v

open Young.SignedInduction

/-- For the two actual tableau paths there is no need to supply
separate diagrams or assume either row formula. -/
theorem chronology
    (all : ∀ (t : ℕ) (ht : t ≤ h), Valid s
      (take (InputStrip.extension c P len V ρ l)
        (show (lower c P).card + p.count t ≤ R.card by have := p.count_le t; omega)).1.val
      (take (OutputStrip.extension c Q T τ out)
        (show S.card + t ≤ S.card + h by omega)).1.val) :
    (selected Q τ P (p.perm ρ)).Chronology := by
  apply chronology_of_initial c Q τ P len p ρ V l T out
  intro t ht
  exact ⟨_,_,take_initial _ _,take_initial _ _,all t ht⟩

end Input

end Fourier.DiagramWindow.RawPrefix
