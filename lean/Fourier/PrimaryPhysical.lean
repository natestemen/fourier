import Fourier.PrimarySlabs

/-!
# Actual supported actions and signed runs in a primary encounter

The representation of the transported chunk is only a proof device.
Each extraction in the orientation changes reduces to an action on
a single contiguous interval of width at most u. Each signed condition
then restricts to the physical interval of that run.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Contents.Reading.Bank Carrier.Circuit Layout Strip

variable {N b : ℕ} {X : Type} {P : Plan N} (D : Action N X)
    (A : Saved P b) (i : Key b) (l : Fin (t b)) (r : Fin (Reading.count b))
    {xs : List Slot} {ms : List Move} (sch : Schedule b) (small : P.x + P.y ≤ b)
    (tr : Trace (initial false (t b) (chunks b)) ms xs)

def action (xs : List Slot) (fit : location A i l r xs + size A i l r ≤ N) :
    Action (size A i l r) X := fun g => D (Benes.put _ fit g)

theorem physical :
    Reading.localAction (shape A i)
      (carried D P b (Secondary.run N (volume A) P.a ms).perm i) (l,r) =
      action D A i l r xs (fits A i l r sch small tr) := by
  funext g
  change D (_ * Benes.put _ (Chunks.fit P (w b) false i)
    ((Reading.carrier (shape A i) b l r).embed g) * _) = D (Benes.put _ _ g)
  apply congrArg D
  erw [slab_perm (shape A i) sch (min_le_left _ _) l r g,Benes.put_put]
  have sub := chunk_bound (shape A i) sch (min_le_left _ _) l r
  have old : Chunks.offset P (w b) false i + Reading.position (shape A i) b l r +
      size A i l r ≤ N := by
    rw [Nat.add_assoc]
    exact (Nat.add_le_add_left sub _).trans (Chunks.fit P (w b) false i)
  have eq := put_natural old (fits A i l r sch small tr) _
    (moved A i l r sch small tr) g
  exact (congrArg (· * (Secondary.run N (volume A) P.a ms).perm⁻¹) eq.symm).trans
    (mul_inv_cancel_right _ _)

abbrev tile := Reading.tile (shape A i) (b := b) (l,r)

def Physical (xs : List Slot) (d : Orientation) (z : X → ℂ) : Prop :=
  ∀ (r : Fin (Reading.count b)) (k : ℕ),
    SignedAt D (location A i l r xs + Reading.offset d (tile A i l r).val k)
      (Reading.length d (tile A i l r).val k) d z

include sch small tr in
theorem physical_sign {d : Orientation} {z : X → ℂ}
    (sig : Reading.Signed (carried D P b (Secondary.run N (volume A) P.a ms).perm i)
      (shape A i) d l z) :
    Physical D A i l xs d z := by
  intro r k
  have f := fits A i l r sch small tr
  have sub := Reading.fits d (tile A i l r) k
  have cap : location A i l r xs + Reading.offset d (tile A i l r).val k +
      Reading.length d (tile A i l r).val k ≤ N := by
    rw [Nat.add_assoc]
    exact (Nat.add_le_add_left sub _).trans f
  refine ⟨cap,fun g => ?_⟩
  have h := sig r k g
  erw [physical D A i l r sch small tr] at h
  erw [← Benes.put_put f sub]
  exact h

variable (m : Bank P b) (full : Chunks.Full m)

theorem request_signed {p : GroupN N} (q : Request (Key b) b) {z : X → ℂ}
    (h : q.Ready (carried D P b p) m z) :
    Reading.Signed (carried D P b p q.id) (shape (Chunks.savedShapes m full) q.id)
      q.sign q.band z := by
  rw [Request.Ready,(full q.id).choose_spec] at h
  exact h

end Fourier.Primary
