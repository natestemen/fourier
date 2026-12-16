import Fourier.RankSort

/-!
# Sorting decisions and sign on a padded word

A pair of strictly increasing alphabets can have entirely different
values. A common rank permutation nevertheless produces identical
switches on their padded words. Replaying the switches in reverse on
one sorted alphabet recovers its permutation, with the recorded sign.
-/

noncomputable section
namespace Fourier.Exterior.Rank
open Equiv Comparator
variable {k h : ℕ} {A : Type} (key : A → ℤ)

structure Array (key : A → ℤ) (k : ℕ) where
  live : Fin k → A
  pad : A
  ordered : StrictMono (key ∘ live)
  above : ∀ i, key (live i) ≤ key pad

variable {key} (v : Array key k) (σ : Perm (Fin k))

def Array.rows (v : Array key k) (σ : Perm (Fin k)) (i : ℕ) : A :=
  if hi : i < k then v.live (σ ⟨i,hi⟩) else v.pad

theorem array_decide (g : Gate) (lt : g.1 < g.2) :
    switch key g (v.rows σ) = test σ g := by
  unfold switch Array.rows test
  by_cases hj : g.2 < k
  · have hi := lt.trans hj
    have cmp (i j) : key (v.live i) < key (v.live j) ↔ i < j := v.ordered.lt_iff_lt
    simp [hi,hj,cmp]
  · by_cases hi : g.1 < k
    · simp [hi,hj,not_lt.mpr (v.above _)]
    · simp [hi,hj]

def flip (g : Gate) (b : Bool) : Perm ℕ := if b then swap g.1 g.2 else 1

theorem flip_back (g : Gate) (b : Bool) (i : ℕ) : flip g b (flip g b i) = i := by
  cases b <;> simp [flip]

theorem exchange (g : Gate) :
    v.rows σ ∘ flip g (test σ g) = v.rows (tick σ g) := by
  unfold tick
  by_cases t : test σ g = true
  · have p : g.1 < k ∧ g.2 < k := by
      by_contra no
      simp [test,no] at t
    rw [flip,if_pos t,place,dif_pos p,if_pos t]
    funext i
    by_cases hi : i < k
    · have e : (swap ⟨g.1,p.1⟩ ⟨g.2,p.2⟩ (⟨i,hi⟩ : Fin k)).val = swap g.1 g.2 i := by
        simp only [swap_apply_def,Fin.ext_iff]
        split_ifs <;> rfl
      rw [Function.comp_apply,← e]
      simp [Array.rows,hi]
    · rw [Function.comp_apply,swap_apply_of_ne_of_ne
        (show i ≠ g.1 from fun h => hi (h ▸ p.1))
        (show i ≠ g.2 from fun h => hi (h ▸ p.2))]
      simp [Array.rows,hi]
  · have eq : place (k := k) g (test σ g) = 1 := by unfold place; split; simp; rfl
    rw [flip,if_neg t,eq,mul_one]
    rfl

def factor (b : Bool) : ℂ := if b then -1 else 1

theorem step_phase (g : Gate) (lt : g.1 < g.2) :
    factor (test σ g) * phase (tick σ g) = phase σ := by
  unfold factor phase tick place
  by_cases t : test σ g = true
  · have p : g.1 < k ∧ g.2 < k := by
      by_contra no
      simp [test,no] at t
    have ne : (⟨g.1,p.1⟩ : Fin k) ≠ ⟨g.2,p.2⟩ := Fin.ne_of_val_ne lt.ne
    simp [p,t,Perm.sign_swap ne]
  · rw [if_neg t]
    split <;> simp

variable (key) in
def braid : Net → (ℕ → A) → (ℕ → A) → (ℕ → A) × (ℕ → A) × Bool
  | [],x,y => (x,y,false)
  | g::gs,x,y =>
    let b := switch key g x
    let z := braid gs (x ∘ flip g b) y
    (z.1,z.2.1 ∘ flip g b,b ^^ z.2.2)

theorem factor_xor (a b : Bool) : factor (a ^^ b) = factor a * factor b := by
  cases a <;> cases b <;> simp [factor]

theorem braided (u : Array key k) {s : Net} {N : ℕ}
    (hs : Supported id N s) (fin : finish s σ = 1) :
    let z := braid key s (v.rows σ) (u.rows 1)
    z.1 = v.rows 1 ∧ z.2.1 = u.rows σ ∧ factor z.2.2 = phase σ := by
  induction s generalizing σ with
  | nil =>
    change σ = 1 at fin
    subst σ
    simp [braid,factor,phase]
  | cons g s ih =>
    have lt : g.1 < g.2 := by
      obtain ⟨i,_,j,_,rfl,e⟩ := hs g List.mem_cons_self
      exact e
    obtain ⟨a,b,e⟩ := ih (tick σ g) (fun _ p => hs _ (List.mem_cons_of_mem _ p)) fin
    rw [braid,array_decide v σ g lt,exchange v]
    refine ⟨a,?_,?_⟩
    · rw [b,← exchange u]
      funext i
      simp [flip_back]
    · rw [factor_xor,e,step_phase σ g lt]

theorem sorted (u : Array key k) (hk : k ≤ 2^h) :
    let z := braid key (sort h id) (v.rows σ) (u.rows 1)
    z.1 = v.rows 1 ∧ z.2.1 = u.rows σ ∧ factor z.2.2 = phase σ :=
  braided v σ u (sort_support _ _) (finish_sort σ hk)

end Fourier.Exterior.Rank
