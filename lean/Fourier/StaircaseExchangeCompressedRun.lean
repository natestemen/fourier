import Fourier.StaircaseExchangeCompressedBank

/-!
# Running the exchange with the paid turns only

The instruction stream is the same one used for the chronological
budget. An occupied index turns by the ranked shift on its current
band positions. The unused public names change the bookkeeping
profile without acting on the state.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Compressed
open Contents Young Secondary Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {N v j z x b : ℕ} {P : Plan N} {B : Shape N} {K H : Tie B}

def run (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (m : Chunks.File P v j) (full : Chunks.Full m) :
    List Slot → Profile → List Step → (Tableau B → ℂ) → Tableau B → ℂ
  | _,_,[],u => u
  | xs,p,.turn k :: ts,u =>
    run B K z f limit m full xs (toggle p k) ts
      (if k.2 < limit k.1 then pivotAt (young B) f p m full xs k u else u)
  | xs,p,.meet t :: ts,u =>
    run B K z f limit m full (advance xs t.moves) p ts
      (t.apply B K (Chunks.savedShapes m full) z u)

def Matches (P : Plan N) (v j z : ℕ) (K H : Tie B) (ts : List Step) :=
  ∀ A : Shapes P v j, ∀ t ∈ forget ts, t.virtual → ∀ h : t.Fits A,
    K (t.plan A h) (word A z t.left t.xs) (word A z t.right t.ys) (Seeds.orient t.left) =
    H (t.plan A h) (word A z t.left t.xs) (word A z t.right t.ys) (Seeds.orient t.left)

theorem run_eq (hx : x ≤ b) (hv : 0 < v) (inside : Within x b P)
    {ts : List Step} (same : Matches P v j z K H ts) (f : Rule) (m : Chunks.File P v j)
    (full : Chunks.Full m) (xs : List Slot) (p : Profile) (u : Tableau B → ℂ) :
    run B K z f (pad x b v) m full xs p ts u = execute B H z f m full xs p ts u := by
  induction ts generalizing xs p u with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | turn k =>
      rw [run,execute,ih same]
      split
      · rfl
      next h =>
        rw [skipped_turn (young_law B) hx hv inside full f p xs k (Nat.le_of_not_lt h)]
    | meet t =>
      have tail : Matches P v j z K H ts :=
        fun A t ht => same A t (List.mem_cons_of_mem _ ht)
      have op : t.apply B K (Chunks.savedShapes m full) z u =
          t.apply B H (Chunks.savedShapes m full) z u := by
        rw [Job.apply,Job.apply]
        split
        next h =>
          split
          next yes => rw [same _ t List.mem_cons_self yes h]
          · rfl
        · rfl
      rw [run,execute,op,ih tail]

def branch (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule) (limit : Bool → ℕ)
    (ts : List Step) (u : Tableau B → ℂ) (m : Chunks.File P v j) :=
  let y := install limit v (Chunks.family P v (young B) false) (dirs f start) (Chunks.keys j) u m
  if h : Chunks.Full m then run B K z f limit m h (origin v j) start ts y else y

theorem branch_eq (hx : x ≤ b) (hv : 0 < v) (inside : Within x b P)
    {ts : List Step} (same : Matches P v j z K H ts) (f : Rule) (u : Tableau B → ℂ) :
    branch (P := P) (v := v) (j := j) B K z f (pad x b v) ts u =
      rankedBranch B H z f ts u := by
  funext m
  rw [branch,rankedBranch,bank,install_eq _ (Chunks.laws P v (young_law B) false)
    (legal hx hv inside)]
  split
  · exact run_eq hx hv inside same _ _ _ _ _ _
  · rfl

def ranked (B : Shape N) (P : Plan N) (v j : ℕ) (K : Tie B) (z : ℕ)
    (f : Rule) (limit : Bool → ℕ) (bs : List Bin) (u : Tableau B → ℂ) :
    Chunks.File P v j → Tableau B → ℂ :=
  clear limit v (Chunks.family P v (young B) true) (dirs f (both start (List.range j)))
    (Chunks.keys j) (branch B K z f limit (script bs j) u)

theorem ranked_eq (hx : x ≤ b) (hv : 0 < v) (inside : Within x b P)
    {bs : List Bin} (same : Matches P v j z K H (script bs j)) (f : Rule) (u : Tableau B → ℂ) :
    ranked B P v j K z f (pad x b v) bs u = Exchange.ranked B P v j H z f bs u := by
  rw [ranked,Exchange.ranked,branch_eq hx hv inside same,
    clear_eq _ (Chunks.laws P v (young_law B) true) (legal hx hv inside)]

theorem side_cap (hx : x ≤ b) (inside : Within x b P) : P.x+P.y ≤ b := by
  obtain ⟨l,r⟩ := inside
  omega

def ordinary (B : Shape N) (P : Plan N) (b x : ℕ) :=
  ranked B P (blockWidth b) (chunks b) (noTie B) 0 ordinaryRule (pad x b (blockWidth b))
    (secondary (bands b))

theorem ordinary_eq (hx : x ≤ b) (big : M ≤ b) (inside : Within x b P)
    (u : Tableau B → ℂ) :
    ordinary B P b x u = Exchange.ordinary B P (blockWidth b) (chunks b) (bands b) u :=
  ranked_eq hx (block_pos big) inside (fun _ _ _ _ _ => rfl) _ u

theorem ordinary_clean (hx : x ≤ b) (big : M ≤ b) (inside : Within x b P)
    (u : Tableau B → ℂ) :
    ordinary B P b x u = put (Reading.Bank.blank _) (young B P.perm u) := by
  rw [ordinary_eq hx big inside]
  exact Exchange.ordinary_clean rfl ((side_cap hx inside).trans (chunk_cover big)) u

end Fourier.Staircase.Exchange.Compressed
