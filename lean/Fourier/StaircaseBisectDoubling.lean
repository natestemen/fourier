import Fourier.StaircaseBisectFields

/-!
# From a one-line permutation to all alternating colors

The interface to standard classical circuitry has two operations. A
permutation join routes a word using old and new keys, and a comparison
returns both a strict-order bit and a minimum. Neither operation knows
about a Beneš network, a tableau, or the Fourier transform.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT

variable {ι : Type} {n b d : ℕ} {X : ι → Bits n}

def Fits (d : ℕ) (f : ι → Fin b → ℕ) : Prop := ∀ i j, f i j < 2^d

def quoteCost (C d b : ℕ) := b * (C * d^3)

structure Primitives (C : ℕ) : Prop where
  join : ∀ {ι : Type} {n b d : ℕ} {X : ι → Bits n} (P : File X)
    (σ τ : ι → GroupN b) (f : ι → Fin b → ℕ),
    1 ≤ d → b ≤ 2^d → P.Constants → P.Perm σ → P.Perm τ → P.Array f → Fits d f →
    ∃ Q, P.Grows Q (quoteCost C d b) ∧
      Q.Array (fun i j => f i ((σ i).symm (τ i j)))
  compare : ∀ {ι : Type} {n b d : ℕ} {X : ι → Bits n} (P : File X)
    (f g : ι → Fin b → ℕ),
    1 ≤ d → b ≤ 2^d → P.Constants → P.Array f → P.Array g → Fits d f → Fits d g →
    ∃ Q, P.Grows Q (quoteCost C d b) ∧
      Q.Array (fun i j => min (f i j) (g i j)) ∧
      Q.Colors (fun i j => decide (f i j < g i j))

variable {C : ℕ} (lib : Primitives C) {P : File X}
    (hd : 1 ≤ d) (hb : b ≤ 2^d)

theorem permFits (hb : b ≤ 2^d) (g : ι → GroupN b) :
    Fits d (fun i j => (g i j).val) := fun i j => (g i j).isLt.trans_le hb

theorem roundFits (g : ι → GroupN b) (k : Fin b → ℕ) (hk : ∀ j, k j < 2^d) (l : ℕ) :
    Fits d (fun i j => (Benes.rounds (g i) k l).value j) := by
  intro i j
  obtain ⟨a,_,e⟩ := Benes.reached (g i) k l j
  exact e.trans_lt (hk _)

include lib hd hb in
theorem doubling (c : P.Constants) {g : ι → GroupN b} (h : P.Perm g)
    (k : Fin b → ℕ) (hk : ∀ j, k j < 2^d) (l : ℕ) :
    ∃ Q, P.Grows Q (3*l * quoteCost C d b) ∧
      Q.Perm (fun i => (Benes.rounds (g i) k l).jump) ∧
      Q.Array (fun i j => (Benes.rounds (g i) k l).value j) := by
  induction l with
  | zero =>
    exact ⟨P,by simpa using File.Grows.refl P,h,c.array k⟩
  | succ l ih =>
    obtain ⟨Q,grow,jump,value⟩ := ih
    let σ := fun i => (Benes.rounds (g i) k l).jump
    let f := fun i => (Benes.rounds (g i) k l).value
    have cc := grow.constants c
    have fits : Fits d f := roundFits g k hk l
    obtain ⟨S,hs,j2⟩ := lib.join Q (fun _ => 1) σ (fun i j => (σ i j).val)
      hd hb cc (cc.perm 1) jump jump (permFits hb σ)
    have cs := hs.constants cc
    obtain ⟨T,ht,v2⟩ := lib.join S (fun _ => 1) σ f hd hb cs
      (cs.perm 1) (hs.perm jump) (hs.array value) fits
    obtain ⟨U,hu,v3,_⟩ := lib.compare T f (fun i j => f i (σ i j)) hd hb
      (ht.constants cs) (ht.array (hs.array value)) v2 fits (fun i j => fits i _)
    refine ⟨U,(((grow.trans hs).trans ht).trans hu).mono ?_,
      hu.array (ht.array j2),v3⟩
    exact le_of_eq (by ring)

end Fourier.Staircase.Bisection.Controls
