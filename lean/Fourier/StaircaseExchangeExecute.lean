import Fourier.StaircaseExchangeSite

/-!
# Executing the ranked script

The only changes of band indices are the explicit Turn instructions.
Each job runs on the current oriented copies. After the last job, a
single inverse save for the final seed of each whole block releases
all the saved registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Young Secondary Contents Carrier.Circuit
open Young.Cut.Panel (Plan)
open Bands.Bank (restoreAll direct_clear)

variable {N v j : ℕ} {P : Plan N} {B : Shape N}
    {xs ys : List Slot} {ps : List Move} {m : Chunks.File P v j}
    {K : Tie B} {p q : Profile} {f : Rule} {ts : List Step} {bs : List Bin}

theorem perm {s : ℕ} {js : List Job} (A : Shapes P v j) (h : Covers P s j (volume A))
    (r : Route (initial false s j) js (initial true s j)) :
    (run N (volume A) P.a (raw js)).perm = P.perm := by
  have t : Trace (slots false s j ++ slots true s j) (raw js)
      (slots true s j ++ slots false s j) := r.steps
  have fit : P.a + (width (volume A) (slots false s j) +
      width (volume A) (slots true s j)) ≤ N := by
    rw [h.first,h.second]; exact Benes.width_fit P
  apply (t.exchange (unique true s j) fit).trans
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Benes.panel_at,Plan.at_slot,h.first,h.second]
  have := P.ab
  have := P.bc
  unfold Plan.x Plan.y
  split_ifs <;> omega

def execute (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule)
    (m : Chunks.File P v j) (full : Chunks.Full m) :
    List Slot → Profile → List Step → (Tableau B → ℂ) → Tableau B → ℂ
  | _,_,[],u => u
  | xs,p,.turn k :: ts,u =>
    execute B K z f m full xs (toggle p k) ts (pivotAt (young B) f p m full xs k u)
  | xs,p,.meet t :: ts,u =>
    execute B K z f m full (advance xs t.moves) p ts (t.apply B K (Chunks.savedShapes m full) z u)

theorem execute_eq (full : Chunks.Full m) (cap : P.x+P.y ≤ v*j)
    (tr : Trace (origin v j) ps xs)
    (styled : Styled f p ts q) (rt : Route xs (forget ts) ys)
    (need : Needs B (v*j) K (forget ts)) (z : ℕ) (u : Tableau B → ℂ) :
    let A := Chunks.savedShapes m full
    execute B K z f m full xs p ts
      (young B (run N (volume A) P.a ps).perm (bank (young B) f p u m)) =
      young B (run N (volume A) P.a (ps ++ raw (forget ts))).perm (bank (young B) f q u m) := by
  dsimp only
  induction styled generalizing xs ps with
  | nil => simp [execute,forget,raw]
  | @turn p q k ts _ ih =>
    rw [execute]
    have turn := pivot_at full (young_law B) cap tr f p k u
    dsimp only at turn
    rw [turn]
    exact ih tr rt need
  | @meet p q t ts ok _ ih =>
    let A := Chunks.savedShapes m full
    let value := young B (run N (volume A) P.a ps).perm (bank (young B) f p u m)
    change Route xs (t :: forget ts) ys at rt
    obtain ⟨a,x,y,l,g⟩ := t
    cases rt with
    | @cons _ _ _ r _ _ _ _ tail =>
      let t : Job := ⟨a,x,y,l,g⟩
      change Trace (origin v j) ps (t.input r) at tr
      have nd : (t.input r).Nodup := tr.perm.nodup_iff.mp (unique _ _ _)
      have len : width (volume A) (t.input r) = P.x + P.y :=
        (width_perm _ tr.perm).symm.trans (total A cap)
      have fit : P.a + width (volume A) (t.input r) ≤ N := by rw [len]; exact Benes.width_fit P
      have h : Job.Ready (young B) t A z value := by
        have left (i : Slot) (hi : i ∈ t.xs) :
            Chunks.AtSeed (young B) A (t.input r) i t.left value := by
          rw [← ok.1 i hi]
          exact moved_seed full (young_law _) cap f p u tr i (by simp [Job.input,hi])
        have right (i : Slot) (hi : i ∈ t.ys) :
            Chunks.AtSeed (young B) A (t.input r) i t.right value := by
          rw [← ok.2 i hi]
          exact moved_seed full (young_law _) cap f p u tr i (by simp [Job.input,hi])
        constructor
        · have e : t.pre ++ t.xs ++ (t.ys ++ r) = t.input r := by
            rw [Job.input,List.append_assoc (t.pre ++ t.xs)]
          exact word_signed (r := t.ys ++ r) (by rwa [e]) (by rwa [e]) (by rwa [e]) z
        · have rdy := word_signed (xs := t.ys) (p := t.pre ++ t.xs) nd fit right z
          dsimp only at rdy
          rw [width_append,← Nat.add_assoc] at rdy
          exact rdy
      have apply := Job.apply_exact nd fit (len.le.trans cap) (need t List.mem_cons_self) h
      have tail' := ih (tr.append (t.trace r)) tail
        (fun a ha => need a (List.mem_cons_of_mem _ ha))
      rw [run_append,List.append_assoc ps,← (young_law B).mul] at tail'
      change execute B K z f m full (t.input r) p (.meet t :: ts) value = _
      rw [execute,(t.trace r).target]
      erw [apply]
      exact tail'

def rankedBranch (B : Shape N) (K : Tie B) (z : ℕ) (f : Rule) (ts : List Step)
    (u : Tableau B → ℂ) (m : Chunks.File P v j) :=
  let y := bank (young B) f start u m
  if h : Chunks.Full m then execute B K z f m h (origin v j) start ts y else y

theorem rankedBranch_eq (cap : P.x+P.y ≤ v*j)
    (styled : Styled f start ts q) (rt : Route (origin v j) (forget ts) (destination v j))
    (need : Needs B (v*j) K (forget ts)) (z : ℕ) (u : Tableau B → ℂ) (m : Chunks.File P v j) :
    rankedBranch B K z f ts u m = young B P.perm (bank (young B) f q u m) := by
  rw [rankedBranch]
  split
  next full =>
    let A := Chunks.savedShapes m full
    have cov : Covers P (ranks v) j (volume A) := covers A Nat.lt_log2_self (by omega) (by omega)
    have eq := execute_eq full cap (.nil _) styled rt need z u
    dsimp only at eq
    rw [run,Benes.Program.perm,(young_law B).one,List.nil_append,perm A cov rt] at eq
    exact eq
  next off =>
    rw [bank_missing (young_law B) f start u m off,bank_missing (young_law B) f q u m off,map_zero]

def ranked (B : Shape N) (P : Plan N) (v j : ℕ) (K : Tie B) (z : ℕ)
    (f : Rule) (bs : List Bin) (u : Tableau B → ℂ) : Chunks.File P v j → Tableau B → ℂ :=
  restoreAll v (Chunks.family P v (young B) true) (dirs f (both start (List.range j)))
    (Chunks.keys j) (rankedBranch B K z f (script bs j) u)

theorem ranked_clean (cap : P.x+P.y ≤ v*j)
    (reg : Regular f bs) (cover : keys bs = List.range (ranks v))
    (need : Needs B (v*j) K (sweep bs j)) (z : ℕ) (u : Tableau B → ℂ) :
    ranked B P v j K z f bs u = put (Reading.Bank.blank _) (young B P.perm u) := by
  have eq := rankedBranch_eq cap (script_style j reg) (script_trace cover j)
    (by rw [script_route]; exact need : Needs B (v*j) K (forget (script bs j))) z u
  rw [ranked,show rankedBranch B K z f (script bs j) u =
    fun m : Chunks.File P v j => young B P.perm (bank (young B) f (both start (List.range j)) u m)
    from funext eq]
  exact direct_clear _ v (Chunks.laws P v (young_law B) false) (Chunks.across P v (young_law B))
    (Chunks.keys j) (Chunks.unique j) u

end Fourier.Staircase.Exchange
