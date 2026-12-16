import Fourier.InputChain
import Fourier.RawPrefix
import Fourier.SignedStream
import Fourier.YoungProduct

/-!
# A selected word as a single signed group column

Identify the old and emitted tableaux at every cut, in physical
coordinates. A forbidden cut forces a zero in the actual group
coefficient. A nonzero ordered path contributes its minor summand
times the arbitrary incoming column.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.PhysicalStream
open Contents Strip Young Young.SignedInduction Equiv Triangular Young.StripSeed
open Boundary.Nodes.Window
open InputStrip (Placement lower)
open OutputStrip (base)

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (DiagramWindow.orient s R) (DiagramWindow.orient s S))
  (Q : (nodes c).table.normalized.Out h) (τ : Perm (Fin h))
  (P : (nodes c).table.normalized.In h) (len : R.card = (lower c P).card + k)
  (p : Placement k h) (ρ : Perm (Fin k))
  (V : Tableau (base (lower c P))) (l : Legal ((InputStrip.valid c P).labels len ∘ ρ))
  (T : Tableau (base S)) (o : Legal ((nodes c).table.normalized.rows Q ∘ τ))

theorem count_step (t : ℕ) (ht : t < h) :
    p.count (t+1) = p.count t ∨ p.count (t+1) = p.count t + 1 := by
  let j : Fin h := ⟨t,ht⟩
  by_cases he : ∃ i, p.slot i = j
  · obtain ⟨i,hi⟩ := he
    right
    change p.count (j.val+1) = p.count j.val + 1
    rw [← hi,p.count_next,p.count_slot]
  · push Not at he
    exact Or.inl (p.count_idle j he)

def stream : Stream S.card h R.card where
  r t := (lower c P).card + p.count t
  start := by
    simp only [Placement.count_zero, Nat.add_zero]
    exact Finset.card_le_card (signedIncoming c h P).property.2.1.le
  step t ht := by have := count_step p t ht; omega
  finish := by rw [Placement.count_full]; exact len.symm

private theorem from_set {A B : YoungDiagram} (e : (A : Set Cell) = (B : Set Cell)) :
    A = B := YoungDiagram.ext (Finset.coe_injective e)

theorem startOK :
    Valid s ((stream c P len p).old (InputStrip.extension c P len V ρ l) 0 (Nat.zero_le _))
      (Stream.out (OutputStrip.extension c Q T τ o) 0 (Nat.zero_le _)) := by
  have a : (stream c P len p).old (InputStrip.extension c P len V ρ l) 0 (Nat.zero_le _) =
      lower c P := by
    apply from_set
    rw [Stream.old, ← take_initial]
    simp only [stream, Placement.count_zero, Nat.add_zero, InputStrip.extension_initial]
  have b : Stream.out (OutputStrip.extension c Q T τ o) 0 (Nat.zero_le _) = S := by
    apply from_set
    rw [Stream.out, ← take_initial]
    exact OutputStrip.extension_initial c Q T τ o
  rw [a,b]
  exact (signedIncoming c h P).property.2.1

def factors : ℝ :=
  ∏ j, (stream c P len p).localWeight s (InputStrip.extension c P len V ρ l)
    (OutputStrip.extension c Q T τ o) j

theorem forced (nz : factors c Q τ P len p ρ V l T o ≠ 0) :
    (selected Q τ P (p.perm ρ)).Chronology :=
  RawPrefix.chronology c Q τ P len p ρ V l T o
    ((stream c P len p).cuts_valid s _ _ nz (startOK c Q τ P len p ρ V l T o))

theorem at_cut (ok : (selected Q τ P (p.perm ρ)).Chronology) (j : Fin h) :
    (stream c P len p).localWeight s (InputStrip.extension c P len V ρ l)
      (OutputStrip.extension c Q T τ o) j =
      (Boundary.Nodes.Window.orient s (event Q τ P (p.perm ρ) ok (diagram_padded c) j)).coeff := by
  let w := selected Q τ P (p.perm ρ)
  have hT (t : ℕ) (ht : t ≤ h) :
      (stream c P len p).old (InputStrip.extension c P len V ρ l) t ht =
        DiagramWindow.orient s (w.oldShape ok t) := by
    apply from_set
    rw [Stream.old, ← take_initial]
    exact InputStrip.chain c P len V p ρ l Q τ ok t ht
  have hU (t : ℕ) (ht : t ≤ h) :
      Stream.out (OutputStrip.extension c Q T τ o) t ht =
        DiagramWindow.orient s (w.emittedShape ok t) := by
    apply from_set
    rw [Stream.out, ← take_initial]
    exact OutputStrip.chain c Q T τ o P (p.perm ρ) ok t ht
  rw [Stream.localWeight, hT, hT, hU, hU, ← weight_eq]
  cases s <;> rfl

theorem minor_product (F : Prefixes h) :
    (factors c Q τ P len p ρ V l T o : ℂ) =
      matrixProduct s F Q τ P (p.perm ρ) (diagram_padded c) := by
  let w := selected Q τ P (p.perm ρ)
  by_cases ok : w.Chronology
  · rw [matrixProduct_eq _ _ _ _ _ _ _ (w.chronology_iff.mp ok), factors, Complex.ofReal_prod]
    exact Finset.prod_congr rfl fun j _ => congrArg Complex.ofReal
      (at_cut c Q τ P len p ρ V l T o ok j)
  · have z : factors c Q τ P len p ρ V l T o = 0 :=
      Classical.byContradiction fun nz => ok (forced c Q τ P len p ρ V l T o nz)
    rw [z, Complex.ofReal_zero, matrixProduct, dif_neg (mt w.chronology_iff.mpr ok)]

theorem single_column (g : GroupN S.card) (F : Prefixes h) :
    (entry s (InputStrip.extension c P len V ρ l) (OutputStrip.extension c Q T τ o)
        ((stream c P len p).perm g h le_rfl) : ℂ) =
      matrixProduct s F Q τ P (p.perm ρ) (diagram_padded c) * (entry s V T g : ℂ) := by
  rw [← minor_product c Q τ P len p ρ V l T o, ← Complex.ofReal_mul]
  exact congrArg Complex.ofReal ((stream c P len p).global s _ _ g
    (by simp only [stream, Placement.count_zero,Nat.add_zero]) V T
    (InputStrip.extension_prefix c P len V ρ l) (OutputStrip.extension_prefix c Q T τ o))

end Fourier.DiagramWindow.PhysicalStream
