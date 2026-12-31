import Fourier.StaircaseExchangeCompressedTie

/-!
# The full large-width compressed exchange

The two-bank computation starts with a clean memory file. Each primary
tie substitutes an open rectangle, the physical pending circuit and one
ordinary compressed exchange, followed by the other rectangle. Public
capacities are unchanged across the two invocations. The exact Young
action and the ordered recursive budget are stated at the same sizes.

The gate and wire inequalities in this module cover the pending words.
They do not cover the mixed cells, basis changes or sorting.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Compressed
open Contents Young Secondary Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {N b m x : ℕ} {B : Shape N} {P : Plan N}

def tied (B : Shape N) (b m x : ℕ) (big : M ≤ b) (wide : b ≤ m) :=
  virtualWith (middleAction b x m) B (blockWidth b) (chunks b) (bands b)
    (Primary.steps b m) (spacing_pos big wide)

theorem agreement (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (inside : Within x b P) :
    Matches P (blockWidth b) (chunks b) (Primary.cutWidth b m) (tied B b m x big wide)
      (virtual B (blockWidth b) (chunks b) (bands b) (Primary.steps b m) (spacing_pos big wide))
      (script (primary (blockWidth b) (Primary.cutWidth b m) (bands b)) (chunks b)) := by
  intro A t ht same fit
  rw [script_route] at ht
  have cap := side_cap hx inside
  have cov : Covers P (bands b) (chunks b) (volume A) :=
    covers A (band_cover b) ((Nat.le_add_right _ _).trans (cap.trans (chunk_cover big)))
      ((Nat.le_add_left _ _).trans (cap.trans (chunk_cover big)))
  have narrow := Within.tie cov inside ht same fit
  obtain ⟨l,r⟩ := slots_fit big wide cov cap ht same
  exact virtual_eq hx big l r narrow B _ _

def large (B : Shape N) (P : Plan N) (b m x : ℕ) (big : M ≤ b) (wide : b ≤ m) :=
  let z := Primary.cutWidth b m
  let v := blockWidth b
  ranked B P v (chunks b) (tied B b m x big wide) z (clamp v z)
    (pad x b v) (primary v z (bands b))

theorem large_eq (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (inside : Within x b P) (u : Tableau B → ℂ) :
    large B P b m x big wide u = Exchange.large B P b m big wide u :=
  ranked_eq hx (block_pos big) inside (agreement hx big wide inside) _ u

theorem large_exact (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (inside : Within x b P) (u : Tableau B → ℂ) :
    large B P b m x big wide u = put (Reading.Bank.blank _) (young B P.perm u) := by
  rw [large_eq hx big wide inside]
  exact Exchange.large_exact big wide (side_cap hx inside) u

theorem actual_split (big : M ≤ b) (wide : b ≤ m) (cap : P.x + P.y ≤ b)
    (u : Tableau B → ℂ) :
    large B P b m P.x big wide u = put (Reading.Bank.blank _) (young B P.perm u) :=
  large_exact (by omega) big wide ⟨le_rfl,by omega⟩ u

theorem large_exchange (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (inside : Within x b P) :
    (∀ u : Tableau B → ℂ,
      large B P b m x big wide u = put (Reading.Bank.blank _) (young B P.perm u)) ∧
    FitsCalls ⟨.exchange,b,m⟩ (largeCalls m b x) ∧
    2 * (pending b m).length ≤ 80*b ∧ Pending.size (bits b m) ≤ 12*b := by
  refine ⟨large_exact hx big wide inside,large_fits hx big dense,?_,pending_wires big wide⟩
  have h := pending_gates big wide dense
  omega

end Fourier.Staircase.Exchange.Compressed
