import Fourier.StaircaseExchangeAlign

/-!
# Shape-independent times of all child calls

The public lists below contain a request exactly at the time of each
batch or virtual cut. Equality of the mapped lists gives equality
of positions, not just equality of counts or relative order.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Stream
open Contents Young Secondary Carrier.Circuit Budget
open Young.Cut.Panel (Plan)

variable {N v j b m x : ℕ} {P : Plan N} {B : Shape N}

def outerSync (b m x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :=
  align (count b) (count b) (outer b m x A)

def innerSync (b x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :=
  align (activeCount b) (activeCount b) (inner b x A)

def outerLayout (b m x : ℕ) :=
  let v := blockWidth b
  let z := Primary.cutWidth b m
  layout (count b) (count b)
    (requests (pad x b v) (script (primary v z (bands b)) (chunks b)))

def innerLayout (b x : ℕ) :=
  layout (activeCount b) (activeCount b)
    (requests (pad x b (blockWidth b)) (script (secondary (bands b)) (chunks b)))

theorem outer_layout (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (A : Shapes P (blockWidth b) (chunks b)) :
    (outerSync b m x A).map Event.mark = outerLayout b m x := by
  rw [outerSync,layout_eq _ _ _ (outer_length hx big wide A).le le_rfl,
    outer,padded,fill_marks,event_marks]
  rfl

theorem inner_layout (hx : x ≤ b) (big : M ≤ b)
    (A : Shapes P (blockWidth b) (chunks b)) :
    (innerSync b x A).map Event.mark = innerLayout b x := by
  rw [innerSync,layout_eq _ _ _ (inner_length hx big A).le le_rfl,
    inner,padded,fill_marks,event_marks]
  rfl

theorem sync_scan (m b x n : ℕ) (cs : List Call) (es : List Event) :
    scan m b x cs (align n n es) = scan m b x cs es := by
  simp only [scan,align_marks]

theorem sync_fits (hx : x ≤ b) (big : M ≤ b) (dense : m^3 < b^8)
    (A : Shapes P (blockWidth b) (chunks b)) :
    FitsCalls ⟨.exchange,b,m⟩ (scan m b x (insideCalls m b x) (outerSync b m x A)) := by
  rw [outerSync,sync_scan]
  exact outer_fits hx big dense A

theorem sync_active (m b x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :
    scan m b x [] (innerSync b x A) = insideCalls m b x := by
  rw [innerSync,sync_scan,inner_scan]

def syncBranch (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) (y : Chunks.File P v j) :=
  let w := Compressed.install limit v (Chunks.family P v (young B) false) (dirs f start)
    (Chunks.keys j) u y
  if h : Chunks.Full y then
    let es := padded (Chunks.savedShapes y h) z limit bs n
    (align n n es).foldl (perform y h K f z) w
  else w

theorem sync_branch_eq (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :
    syncBranch (P := P) (v := v) (j := j) B K z f limit bs n u =
      branch B K z f limit bs n u := by
  funext y
  rw [syncBranch,branch]
  split
  · exact align_action _ _ _ _ _ _ _ _ _
  · rfl

def sync (B : Shape N) (P : Plan N) (v j : ℕ) (K : Tie B) (z : ℕ)
    (f : Rule) (limit : Bool → ℕ) (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :=
  Compressed.clear limit v (Chunks.family P v (young B) true) (dirs f (both start (List.range j)))
    (Chunks.keys j) (syncBranch B K z f limit bs n u)

theorem sync_eq (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (bs : List Bin) (n : ℕ) (u : Tableau B → ℂ) :
    sync B P v j K z f limit bs n u = apply B P v j K z f limit bs n u := by
  rw [sync,apply,sync_branch_eq]

def syncLarge (B : Shape N) (P : Plan N) (b m x : ℕ) (big : M ≤ b) (wide : b ≤ m) :=
  let z := Primary.cutWidth b m
  let v := blockWidth b
  sync B P v (chunks b) (Compressed.tied B b m x big wide) z (clamp v z)
    (pad x b v) (primary v z (bands b)) (count b)

theorem sync_exact (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (inside : Within x b P) (u : Tableau B → ℂ) :
    syncLarge B P b m x big wide u = put (Reading.Bank.blank _) (young B P.perm u) := by
  unfold syncLarge
  rw [sync_eq]
  exact large_exact hx big wide inside u

theorem sync_subword {L : YoungDiagram} (b x : ℕ) (P : Plan L.card)
    (u : Tableau (⟨L,rfl⟩ : Shape L.card) → ℂ) :
    Compressed.subword L b x P u =
      sync (⟨L,rfl⟩ : Shape L.card) P (blockWidth b) (chunks b) (noTie _) 0 ordinaryRule
        (pad x b (blockWidth b)) (secondary (bands b)) (activeCount b) u (Reading.Bank.blank _) := by
  rw [sync_eq]
  exact active_subword b x P u

end Fourier.Staircase.Exchange.Stream
