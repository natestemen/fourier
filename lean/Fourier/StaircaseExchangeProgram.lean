import Fourier.StaircaseExchangeEventPad

/-!
# Exchange action using the padded streams

Both the primary and the secondary script have a public event count.
Only the bank's shape coordinates enter the event-generation function.
Within each summand the same ordered operations act on every copy.
The final bank is blank, including all the auxiliary occupancy flags.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Stream
open Contents Young Secondary Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {N v j b x m : ℕ} {P : Plan N} {B : Shape N}

def branch (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) (y : Chunks.File P v j) :=
  let w := Compressed.install limit v (Chunks.family P v (young B) false) (dirs f start)
    (Chunks.keys j) u y
  if h : Chunks.Full y then
    (padded (Chunks.savedShapes y h) z limit bs n).foldl (perform y h K f z) w
  else w

theorem branch_eq (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :
    branch (P := P) (v := v) (j := j) B K z f limit bs n u =
      Compressed.branch B K z f limit (script bs j) u := by
  funext y
  rw [branch,Compressed.branch]
  split
  · rw [padded,fill_action,events_action]
  · rfl

def apply (B : Shape N) (P : Plan N) (v j : ℕ) (K : Tie B) (z : ℕ)
    (f : Rule) (limit : Bool → ℕ) (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :
    Chunks.File P v j → Tableau B → ℂ :=
  Compressed.clear limit v (Chunks.family P v (young B) true) (dirs f (both start (List.range j)))
    (Chunks.keys j) (branch B K z f limit bs n u)

theorem apply_eq (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :
    apply B P v j K z f limit bs n u = Compressed.ranked B P v j K z f limit bs u := by
  rw [apply,Compressed.ranked,branch_eq]

def active (B : Shape N) (P : Plan N) (b x : ℕ) :=
  apply B P (blockWidth b) (chunks b) (noTie B) 0 ordinaryRule (pad x b (blockWidth b))
    (secondary (bands b)) (activeCount b)

theorem active_eq (b x : ℕ) (u : Tableau B → ℂ) :
    active B P b x u = Compressed.ordinary B P b x u := apply_eq _ _ _ _ _ _ u

theorem active_exact (hx : x ≤ b) (big : M ≤ b) (inside : Within x b P) (u : Tableau B → ℂ) :
    active B P b x u = put (Reading.Bank.blank _) (young B P.perm u) := by
  rw [active_eq,Compressed.ordinary_clean hx big inside]

/-- This is the exact active operation called between the two open
rectangles, on an input that may still carry both outside fillings. -/
theorem active_subword {L : YoungDiagram} (b x : ℕ) (P : Plan L.card)
    (u : Tableau (⟨L,rfl⟩ : Shape L.card) → ℂ) :
    Compressed.subword L b x P u =
      active (⟨L,rfl⟩ : Shape L.card) P b x u (Reading.Bank.blank _) := by
  rw [active_eq]
  rfl

def large (B : Shape N) (P : Plan N) (b m x : ℕ) (big : M ≤ b) (wide : b ≤ m) :=
  let z := Primary.cutWidth b m
  let v := blockWidth b
  apply B P v (chunks b) (Compressed.tied B b m x big wide) z (clamp v z)
    (pad x b v) (primary v z (bands b)) (count b)

theorem large_eq (big : M ≤ b) (wide : b ≤ m) (x : ℕ) (u : Tableau B → ℂ) :
    large B P b m x big wide u = Compressed.large B P b m x big wide u :=
  apply_eq _ _ _ _ _ _ u

theorem large_exact (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (inside : Within x b P) (u : Tableau B → ℂ) :
    large B P b m x big wide u = put (Reading.Bank.blank _) (young B P.perm u) := by
  rw [large_eq,Compressed.large_exact hx big wide inside]

theorem large_exchange (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (inside : Within x b P) :
    (∀ u : Tableau B → ℂ,
      large B P b m x big wide u = put (Reading.Bank.blank _) (young B P.perm u)) ∧
    (∀ A : Shapes P (blockWidth b) (chunks b),
      (outer b m x A).length = count b ∧
      FitsCalls ⟨.exchange,b,m⟩ (scan m b x (insideCalls m b x) (outer b m x A))) ∧
    (∀ {n} {Q : Plan n} (A : Shapes Q (blockWidth b) (chunks b)),
      (inner b x A).length = activeCount b ∧
      scan m b x [] (inner b x A) = insideCalls m b x) ∧
    2 * (pending b m).length ≤ 80*b ∧ Pending.size (bits b m) ≤ 12*b := by
  refine ⟨large_exact hx big wide inside,fun A => ⟨outer_length hx big wide A,
    outer_fits hx big dense A⟩,fun A => ⟨inner_length hx big A,inner_scan _ _ _ A⟩,?_,
    pending_wires big wide⟩
  have h := pending_gates big wide dense
  omega

end Fourier.Staircase.Exchange.Stream
