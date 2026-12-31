import Fourier.StaircaseProfileCounter

/-!
# Writing all active lengths, in their first-slot headers

Each lane has its own list of count scans. Running the column scans
first leaves every initial row header clear. No per-line workspace
is carried across the boundary between two scans.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT

variable {w q m h n : ℕ} {r : ℕ → ℕ}

abbrev Scans (w q n : ℕ) (r : ℕ → ℕ) := (i : Fin n) → Counter w q (r i.val)

namespace Lane
variable (L : Lane m h n r) (S : Scans w q n r) (p : ℕ) (le : w ≤ m+2)

def scan := run (fun i => (S i).word (L.head i) p le)

theorem scan_cost : (L.scan S p le).length ≤ (∑ i ∈ Finset.range n, r i) * (303*(m+2)) := by
  rw [Finset.sum_mul]
  exact run_price _ _ fun _ => Counter.cost _ _ _ _

variable (z : Fields m h) (k : ℕ → ℕ)

def fill (t : ℕ) : Fields m h := Function.extend L.head
  (fun i => if i.val < t then Digit.binary _ (k i.val) else z (L.head i)) z

theorem at_head (t : ℕ) (i : Fin n) :
    L.fill z k t (L.head i) = if i.val < t then Digit.binary _ (k i.val) else z (L.head i) :=
  L.head.injective.extend_apply _ _ _

theorem away (t : ℕ) {j : Fin h} (miss : j ∉ Set.range L.head) : L.fill z k t j = z j :=
  Function.extend_apply' _ _ _ miss

theorem empty_fill : L.fill z k 0 = z := by
  funext j
  by_cases hit : j ∈ Set.range L.head
  · obtain ⟨i,rfl⟩ := hit
    simp [at_head]
  exact L.away z k _ hit

theorem full_fill : L.fill z k n = L.set k z := by
  rw [fill,set]
  exact congrArg (fun f => Function.extend L.head f z)
    (funext fun i => if_pos i.isLt)

theorem step (i : Fin n) :
    L.fill z k (i.val+1) = Function.update (L.fill z k i.val) (L.head i) (Digit.binary _ (k i.val)) := by
  funext j
  by_cases same : j = L.head i
  · subst j; rw [Function.update_self,at_head,if_pos (Nat.lt_succ_self _)]
  rw [Function.update_of_ne same]
  by_cases hit : j ∈ Set.range L.head
  · obtain ⟨l,rfl⟩ := hit
    have ne : l.val ≠ i.val := fun h => same (congrArg L.head (Fin.ext h))
    have eq : l.val < i.val+1 ↔ l.val < i.val := by omega
    simp only [at_head,eq]
  rw [away _ _ _ _ hit,away _ _ _ _ hit]

theorem scan_apply (tag : Bits q)
    (reports : ∀ i, (S i).Reports tag (k i.val)) (fresh : ∀ i, z (L.head i) = blank _) :
    eval (L.scan S p le) (state p (fun _ => blank _) z tag) =
      state p (fun _ => blank _) (L.set k z) tag := by
  let v := fun t => state p (fun _ => blank _) (L.fill z k t) tag
  have eq (i : Fin n) : eval ((S i).word (L.head i) p le) (v i.val) = v (i.val+1) := by
    dsimp only [v]
    rw [L.step]
    apply Counter.apply _ _ _ _ _ _ _ (reports i)
    rw [at_head,if_neg (Nat.lt_irrefl _),fresh i]
  have e := run_at _ v eq
  simp only [v,empty_fill,full_fill] at e
  exact e

end Lane

namespace Pair
variable {n : Bool → ℕ} {r : Bool → ℕ → ℕ}
    (P : Pair m h n r) (S : ∀ c, Scans w q (n c) (r c)) (p : ℕ) (le : w ≤ m+2)

def scan := (P.bank true).scan (S true) p le ++ (P.bank false).scan (S false) p le

theorem scan_apply (tag : Bits q) (k : Bool → ℕ → ℕ)
    (reports : ∀ c i, (S c i).Reports tag (k c i.val)) :
    eval (P.scan S p le) (state p (fun _ => blank _) (fun _ => blank _) tag) =
      P.beginAt k p tag := by
  rw [scan,eval_append,Lane.scan_apply _ _ _ _ _ _ _ (reports true) (fun _ => rfl),
    Lane.scan_apply _ _ _ _ _ _ _ (reports false)]
  · rfl
  intro i
  apply Function.extend_apply'
  rintro ⟨j,e⟩
  exact P.apart _ _ j.isLt i.isLt _ _ e

end Pair
end Fourier.Staircase.Profile.Factor
