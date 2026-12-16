import Fourier.SegmentedScan

/-!
# Oblivious comparator networks and their odd-even merge schedule

Addresses are natural numbers. A support theorem below restricts every
access to the finite public interval on which the network is used.
A comparator is always an actual permutation of the input records, so
ties and repeated requests never lose a record.
-/

namespace Fourier.Comparator
abbrev Gate := ℕ × ℕ
abbrev Net := List Gate
abbrev Address := ℕ → ℕ

variable {I : Type*} (key : I → ℤ)

def switch (g : Gate) (v : ℕ → I) := decide (key (v g.2) < key (v g.1))
def step (g : Gate) (v : ℕ → I) :=
  if switch key g v then v ∘ Equiv.swap g.1 g.2 else v

def run : Net → (ℕ → I) → ℕ → I
  | [],v => v
  | g::gs,v => run gs (step key g v)

theorem append (a b : Net) (v : ℕ → I) :
    run key (a++b) v = run key b (run key a v) := by
  induction a generalizing v with
  | nil => rfl
  | cons g gs ih => exact ih _

theorem left (a b : ℕ) (v : ℕ → I) (c : ℤ) :
    key (step key (a,b) v a) ≤ c ↔ key (v a) ≤ c ∨ key (v b) ≤ c := by
  by_cases e : key (v b) < key (v a) <;> simp [step,switch,e] <;> omega

theorem right (a b : ℕ) (v : ℕ → I) (c : ℤ) :
    key (step key (a,b) v b) ≤ c ↔ key (v a) ≤ c ∧ key (v b) ≤ c := by
  by_cases e : key (v b) < key (v a) <;> simp [step,switch,e] <;> omega

theorem other (g : Gate) (v : ℕ → I) {i : ℕ} (ha : i ≠ g.1) (hb : i ≠ g.2) :
    step key g v i = v i := by
  simp [step,ite_apply,Equiv.swap_apply_of_ne_of_ne ha hb]

theorem untouched (s : Net) (v : ℕ → I) {i : ℕ}
    (h : ∀ g ∈ s, i ≠ g.1 ∧ i ≠ g.2) : run key s v i = v i := by
  induction s generalizing v with
  | nil => rfl
  | cons g gs ih =>
    rw [run,ih _ (fun g e => h g (List.mem_cons_of_mem _ e))]
    exact other _ _ _ (h _ (by simp)).1 (h _ (by simp)).2

/-- Stitch n adjacent pairs with odd left endpoints. -/
def stitch (w : Address) : ℕ → Net
  | 0 => []
  | n+1 => stitch w n ++ [(w (2*n+1),w (2*n+2))]

theorem stitch_mem {w : Address} {n : ℕ} {g : Gate} (h : g ∈ stitch w n) :
    ∃ i < n, g = (w (2*i+1),w (2*i+2)) := by
  induction n with
  | zero => simp [stitch] at h
  | succ n ih =>
    rw [stitch,List.mem_append,List.mem_singleton] at h
    rcases h with h|h
    · obtain ⟨i,hi,e⟩ := ih h
      exact ⟨i,by omega,e⟩
    · exact ⟨n,by omega,h⟩

theorem stitch_outside (v : ℕ → I) {w : Address} (hw : Function.Injective w) {n k : ℕ}
    (hk : k = 0 ∨ 2*n < k) : run key (stitch w n) v (w k) = v (w k) := by
  apply untouched
  intro g hg
  obtain ⟨i,hi,rfl⟩ := stitch_mem hg
  exact ⟨hw.ne (by omega),hw.ne (by omega)⟩

theorem stitch_at (v : ℕ → I) {w : Address} (hw : Function.Injective w) {n i : ℕ} (hi : i < n)
    (c : ℤ) :
    (key (run key (stitch w n) v (w (2*i+1))) ≤ c ↔
      key (v (w (2*i+1))) ≤ c ∨ key (v (w (2*i+2))) ≤ c) ∧
    (key (run key (stitch w n) v (w (2*i+2))) ≤ c ↔
      key (v (w (2*i+1))) ≤ c ∧ key (v (w (2*i+2))) ≤ c) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [stitch,append,run,run]
    by_cases e : i = n
    · subst i
      rw [left,right,stitch_outside key v hw (show 2*n+1 = 0 ∨ 2*n < 2*n+1 by omega),
        stitch_outside key v hw (show 2*n+2 = 0 ∨ 2*n < 2*n+2 by omega)]
      exact ⟨Iff.rfl,Iff.rfl⟩
    · rw [other key _ _ (hw.ne (by dsimp; omega)) (hw.ne (by dsimp; omega)),
        other key _ _ (hw.ne (by dsimp; omega)) (hw.ne (by dsimp; omega))]
      exact ih (by omega)

def even (w : Address) (i : ℕ) := w (2*i)
def odd (w : Address) (i : ℕ) := w (2*i+1)

theorem even_inj {w : Address} (h : Function.Injective w) : Function.Injective (even w) :=
  fun _ _ e => by have := h e; omega

theorem odd_inj {w : Address} (h : Function.Injective w) : Function.Injective (odd w) :=
  fun _ _ e => by have := h e; omega

/-- Merge two sorted runs of 2^h records each. -/
def merge : ℕ → Address → Net
  | 0,w => [(w 0,w 1)]
  | h+1,w => merge h (even w) ++ merge h (odd w) ++ stitch w (2^(h+1)-1)

def Supported (w : Address) (n : ℕ) (s : Net) :=
  ∀ g ∈ s, ∃ i < n, ∃ j < n, g = (w i,w j) ∧ i < j

theorem merge_support (h : ℕ) (w : Address) : Supported w (2*2^h) (merge h w) := by
  induction h generalizing w with
  | zero =>
    intro g hg
    simp [merge] at hg
    exact ⟨0,by decide,1,by decide,hg,by decide⟩
  | succ h ih =>
    intro g hg
    rw [merge,List.mem_append,List.mem_append] at hg
    rw [pow_succ]
    rcases hg with (hg|hg)|hg
    · obtain ⟨i,hi,j,hj,rfl,e⟩ := ih _ _ hg
      exact ⟨2*i,by omega,2*j,by omega,rfl,by omega⟩
    · obtain ⟨i,hi,j,hj,rfl,e⟩ := ih _ _ hg
      exact ⟨2*i+1,by omega,2*j+1,by omega,rfl,by omega⟩
    · obtain ⟨i,hi,rfl⟩ := stitch_mem hg
      rw [pow_succ] at hi
      exact ⟨2*i+1,by omega,2*i+2,by omega,rfl,by omega⟩

theorem outside (v : ℕ → I) {w : Address} {n : ℕ} {s : Net} (hs : Supported w n s)
    (i : ℕ) (h : ∀ j < n, i ≠ w j) : run key s v i = v i := by
  apply untouched
  intro g hg
  obtain ⟨a,ha,b,hb,rfl,_⟩ := hs g hg
  exact ⟨h a ha,h b hb⟩

theorem stitch_price (w : Address) (n : ℕ) : (stitch w n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [stitch,ih]

theorem merge_price (h : ℕ) (w : Address) : (merge h w).length ≤ 2^h*(h+1) := by
  induction h generalizing w with
  | zero => simp [merge]
  | succ h ih =>
    rw [merge,List.length_append,List.length_append,stitch_price,pow_succ]
    apply (Nat.add_le_add_right (Nat.add_le_add (ih _) (ih _)) _).trans
    nlinarith [show 2^h*2-1 ≤ 2^h*2 by omega]

end Fourier.Comparator
