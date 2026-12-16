import Fourier.PrimaryVirtual

/-!
# Support of the active input to a virtual exchange

The right prefix is a spectator of every singleton sweep. Hence
the cut action operates on the rounded shape itself, even for an
arbitrary left input and in an arbitrary compressed hit-table fiber.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut Young.Cut.Panel Young.SignedInduction Contents RectangleSchedule.Geometry

variable {N n k l : ℕ}

theorem address_last {A : Shape N} {B : Shape (N+1)} (h : A.val ≤ B.val)
    (Y : Tableau A) (early : n ≤ N) :
    address (addLast h Y) n = address Y n := by
  rw [address_eq _ (early.trans (Nat.le_succ _)),address_eq _ early]
  apply congrArg (Sigma.mk n)
  apply take_eq
  intro i j e
  let t : Fin N := ⟨j.val,j.isLt.trans_le early⟩
  rw [show i = t.castSucc from Fin.ext e,addLast_box]
  exact take_extends Y early t j rfl

def scaleRight (n : ℕ) (f : Root) (z : Label N → ℂ) (a : Label N) :=
  z a * origin f a.2.2 n

theorem suffix_scale (f : Root) (z : Space n k) :
    suffix n k (fun a => scaleRight n f (z a)) = scaleRight n f (suffix n k z) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    funext a
    obtain ⟨B,X,Y⟩ := a
    obtain ⟨⟨⟨A,h⟩,Y⟩,rfl⟩ := (Grid.splitTableau B).surjective Y
    change suffix n (k+1) _ ⟨B,X,addLast h Y⟩ =
      scaleRight n f (suffix n (k+1) z) ⟨B,X,addLast h Y⟩
    simp only [suffix,Grid.sweep_eq,scaleRight,induction_step_apply,Finset.sum_mul]
    have row (i : Fin (n+k+1)) (P : Tableau A) :
        suffix n k (fun a => scaleRight n f (z (i,a))) ⟨A,P,Y⟩ =
          suffix n k (fun a => z (i,a)) ⟨A,P,Y⟩ * origin f Y n :=
      congrFun (ih (fun a => z (i,a))) ⟨A,P,Y⟩
    simp only [row,origin,mul_assoc]
    erw [address_last h Y (Nat.le_add_right n k)]

theorem reverse_scale (f : Root) (z : Label (n+k) → ℂ) :
    reverse n k (scaleRight n f z) = fun a => scaleRight n f (reverse n k z a) := by
  have eq := suffix_scale f (reverse n k z)
  rw [suffix_reverse] at eq
  rw [← eq,reverse_suffix]

def bare (V : Series N l) (z : SignedInduction.Path N → ℂ) (a : Label N) :=
  z ⟨a.1,a.2.1⟩ * V.g.rowWave V.D l a.2.2

theorem seed_factor (V : Series (n+k) l) (start : V.cut 0 = n)
    (f : Root) (z : SignedInduction.Path (n+k) → ℂ) :
    V.seed f z = scaleRight n f (bare V z) := by
  funext a
  change (V.D 0).card = n at start
  rw [Series.seed,Series.wave,chainAmp,start,scaleRight,bare,mul_assoc]

theorem read_shape (V : Series (n+k) l) (start : V.cut 0 = n)
    {R : Type} (L : Fin (n+k) → R) (z : SignedInduction.Path (n+k) → ℂ)
    (T : (V.colors start).Record L) (a : Label n)
    (nz : (V.colors start).read L (V.seed (anchor (V.D 0)) z) T a ≠ 0) :
    a.1.val = V.D 0 := by
  simp only [Colors.read,seed_factor V start,reverse_scale,Pi.smul_apply,smul_eq_mul,scaleRight,
    origin_eq _ _ (le_refl n),take_full,anchor,singleRoot] at nz
  split at nz
  next e => exact congrArg (fun w : Address => w.2.1.val) e
  next => simp at nz

end Fourier.Primary
