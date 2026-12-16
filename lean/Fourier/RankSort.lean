import Fourier.ComparatorSort
import Fourier.Exterior

/-!
# Rank sorting on the active prefix

Inactive records are equal sentinels after every live key. Thus the
public schedule can run on all sizes. On a distinct input the decisions
are determined by the permutation of its ranks alone.
-/

noncomputable section
namespace Fourier.Exterior.Rank
open Equiv Comparator
variable {k h : ℕ} (σ : Perm (Fin k))

def place (g : Gate) (b : Bool) : Perm (Fin k) :=
  if p : g.1 < k ∧ g.2 < k then
    if b then swap ⟨g.1,p.1⟩ ⟨g.2,p.2⟩ else 1
  else 1

def test (g : Gate) : Bool :=
  if p : g.1 < k ∧ g.2 < k then decide (σ ⟨g.2,p.2⟩ < σ ⟨g.1,p.1⟩) else false

def tick (g : Gate) := σ * place g (test σ g)

def finish : Net → Perm (Fin k) → Perm (Fin k)
  | [],τ => τ
  | g::gs,τ => finish gs (tick τ g)

def extend (i : ℕ) : ℤ := if hi : i < k then (σ ⟨i,hi⟩).val else k

theorem decision (g : Gate) (lt : g.1 < g.2) : switch id g (extend σ) = test σ g := by
  unfold switch extend test
  by_cases hj : g.2 < k
  · have hi := lt.trans hj
    simp [hi,hj]
  · by_cases hi : g.1 < k
    · simp [hi,hj,not_lt.mpr (σ ⟨g.1,hi⟩).isLt.le]
    · simp [hi,hj]

theorem step_at (g : Gate) (lt : g.1 < g.2) :
    step id g (extend σ) = extend (tick σ g) := by
  rw [step,decision σ g lt,tick]
  by_cases t : test σ g = true
  · have p : g.1 < k ∧ g.2 < k := by
      by_contra no
      simp [test,no] at t
    rw [if_pos t,place,dif_pos p,if_pos t]
    funext i
    by_cases hi : i < k
    · have e : (swap ⟨g.1,p.1⟩ ⟨g.2,p.2⟩ (⟨i,hi⟩ : Fin k)).val = swap g.1 g.2 i := by
        simp only [swap_apply_def,Fin.ext_iff]
        split_ifs <;> rfl
      rw [Function.comp_apply,← e]
      simp [extend,hi]
    · rw [Function.comp_apply,swap_apply_of_ne_of_ne
        (show i ≠ g.1 from fun h => hi (h ▸ p.1))
        (show i ≠ g.2 from fun h => hi (h ▸ p.2))]
      simp [extend,hi]
  · have eq : place (k := k) g (test σ g) = 1 := by unfold place; split; simp; rfl
    rw [if_neg t,eq,mul_one]

theorem finish_at {s : Net} {N : ℕ} (hs : Supported id N s) :
    run id s (extend σ) = extend (finish s σ) := by
  induction s generalizing σ with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨i,_,j,_,rfl,lt⟩ := hs g List.mem_cons_self
    rw [run,step_at σ _ lt,finish]
    exact ih _ (fun _ h => hs _ (List.mem_cons_of_mem _ h))

theorem finish_sort (hk : k ≤ 2^h) : finish (sort h id) σ = 1 := by
  have ok := sort_sorted id h (Function.injective_id) (extend σ)
  rw [finish_at σ (sort_support h id)] at ok
  let τ := finish (sort h id) σ
  have inc : StrictMono τ := by
    intro i j hij
    have e := ok _ _ (show i.val < j.val from hij) (j.isLt.trans_le hk)
    have lt : τ i ≤ τ j := by
      change (τ i).val ≤ (τ j).val
      simpa only [extend,id_eq,dif_pos i.isLt,dif_pos j.isLt, Int.ofNat_le] using e
    exact lt_of_le_of_ne lt (τ.injective.ne hij.ne)
  exact Equiv.ext fun i => le_antisymm (inc.apply_le (x := i)) (inc.le_apply (x := i))

end Fourier.Exterior.Rank
