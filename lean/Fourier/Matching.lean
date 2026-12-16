import Fourier.Prefix
import Fourier.Transversal

/-!
# Live matching at a straight cut

After the first n columns, k columns remain. Store their image positions
as successive deletion ranks, with the last column outermost. Decoding
reconstructs each pending image and the increasing list of active slots.
The action of any image permutation moves the matching, and induces an
ordinary permutation on the active ranks. These formulas include n=0
and k=0.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Equiv Prefix

def Mask (n : ℕ) : ℕ → Type
  | 0 => Unit
  | k+1 => Fin (n+k+1) × Mask n k

instance maskFinite (n : ℕ) : (k : ℕ) → Fintype (Mask n k)
  | 0 => inferInstanceAs (Fintype Unit)
  | k+1 =>
    letI := maskFinite n k
    inferInstanceAs (Fintype (Fin (n+k+1) × Mask n k))

def pack (n : ℕ) : (k : ℕ) → Mask n k × GroupN n ≃ GroupN (n+k)
  | 0 => (Equiv.prodComm Unit (GroupN n)).trans (Equiv.prodUnique _ _)
  | k+1 => ((Equiv.prodAssoc _ _ _).trans
      (Equiv.prodCongr (Equiv.refl _) (pack n k))).trans (cosets (n+k))

variable {n k : ℕ}

theorem pack_succ (i : Fin (n+k+1)) (a : Mask n k) (p : GroupN n) :
    pack n (k+1) ((i,a),p) = cycle i * fixLast (pack n k (a,p)) := rfl

def base (a : Mask n k) := pack n k (a,1)

theorem pack_mul (a : Mask n k) (p : GroupN n) :
    pack n k (a,p) = base a * embed p k := by
  induction k with
  | zero => exact (one_mul p).symm
  | succ k ih =>
    obtain ⟨i,a⟩ := (show Fin (n+k+1) × Mask n k from a)
    simp only [base] at *
    rw [pack_succ, pack_succ, embed, ih a, fixLast_mul, mul_assoc]

/-- Increasing enumeration of the active image positions. -/
def slot (a : Mask n k) (j : Fin n) : Fin (n+k) := base a (j.castAdd k)

theorem slots_increasing (a : Mask n k) : StrictMono (slot a) := by
  induction k with
  | zero => exact fun _ _ h => h
  | succ k ih =>
    obtain ⟨i,a⟩ := (show Fin (n+k+1) × Mask n k from a)
    have form (j : Fin n) : slot (k := k+1) (n := n) (i,a) j =
        cycle i (slot a j).castSucc := by
      change pack n (k+1) ((i,a),1) (j.castAdd k).castSucc = _
      rw [pack_succ, Perm.mul_apply, fixLast_cast]
      rfl
    intro r s h
    rw [form, form, cycle_cast, cycle_cast]
    have hh := Fin.lt_def.mp (ih a h)
    split_ifs <;> simp only [Fin.lt_def, Fin.val_castSucc, Fin.val_succ] <;> omega

theorem active (a : Mask n k) (p : GroupN n) (i : Fin n) :
    pack n k (a,p) (i.castAdd k) = slot a (p i) := by
  rw [pack_mul, Perm.mul_apply, embed_cast]
  rfl

theorem pending (a : Mask n k) (p : GroupN n) (i : Fin (n+k)) (hi : n ≤ i.val) :
    pack n k (a,p) i = base a i := by
  rw [pack_mul, Perm.mul_apply, embed_suffix _ _ hi]

def move (g : GroupN (n+k)) (a : Mask n k) : Mask n k :=
  ((pack n k).symm (g * base a)).1

def rank (g : GroupN (n+k)) (a : Mask n k) : GroupN n :=
  ((pack n k).symm (g * base a)).2

theorem decompose (g : GroupN (n+k)) (a : Mask n k) :
    pack n k (move g a, rank g a) = g * base a :=
  (pack n k).apply_symm_apply _

theorem move_active (g : GroupN (n+k)) (a : Mask n k) (i : Fin n) :
    slot (move g a) (rank g a i) = g (slot a i) := by
  rw [← active, decompose]
  rfl

theorem move_pending (g : GroupN (n+k)) (a : Mask n k) (i : Fin (n+k)) (hi : n ≤ i.val) :
    base (move g a) i = g (base a i) := by
  rw [← pending _ (rank g a) _ hi, decompose]
  rfl

theorem embed_mul (p q : GroupN n) (k : ℕ) :
    embed (p*q) k = embed p k * embed q k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [embed, embed, embed, ih, fixLast_mul]

theorem relabel (g : GroupN (n+k)) (a : Mask n k) (p : GroupN n) :
    pack n k (move g a, rank g a * p) = g * pack n k (a,p) := by
  rw [pack_mul, embed_mul, ← mul_assoc, ← pack_mul, decompose, pack_mul a, mul_assoc]

theorem compose (f g : GroupN (n+k)) (a : Mask n k) :
    move (f*g) a = move f (move g a) ∧ rank (f*g) a = rank f (move g a) * rank g a := by
  have h : (move (f*g) a, rank (f*g) a) = (move f (move g a), rank f (move g a) * rank g a) :=
    (pack n k).injective (by rw [decompose, relabel, decompose, mul_assoc])
  exact Prod.mk.inj h

theorem undo (g : GroupN (n+k)) (a : Mask n k) :
    move g⁻¹ (move g a) = a ∧ rank g⁻¹ (move g a) = (rank g a)⁻¹ := by
  have h : (move g⁻¹ (move g a), rank g⁻¹ (move g a) * rank g a) = (a,1) :=
    (pack n k).injective (by rw [relabel, decompose, inv_mul_cancel_left]; rfl)
  exact ⟨(Prod.mk.inj h).1, eq_inv_of_mul_eq_one_left (Prod.mk.inj h).2⟩

end Fourier.Young.Cut
