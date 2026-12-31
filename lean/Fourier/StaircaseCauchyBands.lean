import Fourier.StaircaseCauchyCandidates

/-!
# Sorting the physical endpoints puts them in compact rank order

A high bit distinguishes empty records. Every good coordinate has a
unique preimage, and all bad records have the same all-zero payload.
The comparator route can permute ties arbitrarily.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Band

def vacant (d : ℕ) := Rect.code d 0 true
def entry (d : ℕ) (b : Bool) (z : ℕ) := if b then Rect.code d z false else vacant d

structure Hits {m d : ℕ} {I : Type} [LinearOrder I] (v : I → ℕ)
    (raw : Fin m → Bits (d+1)) : Prop where
  small : ∀ i, v i < 2^d
  mono : StrictMono v
  exactHit : ∀ i, ∃! j, raw j = Rect.code d (v i) false
  sound : ∀ j, raw j = vacant d ∨ ∃ i, raw j = Rect.code d (v i) false

variable {m d : ℕ} {I : Type} [LinearOrder I] {v : I → ℕ}
    {raw : Fin m → Bits (d+1)}

theorem present {z : ℕ} (h : z < 2^d) :
    Compare.value (Rect.code d z false) = z := by
  rw [value_last,Rect.code_low,Digit.binary_value _ _ h]
  simp [Rect.code]

theorem absent (d : ℕ) : Compare.value (vacant d) = 2^d := by
  rw [vacant,value_last,Rect.code_low,Digit.binary_value _ _ (Nat.two_pow_pos _)]
  simp [Rect.code]

theorem build (f : Fin m → Bool) (q : Fin m → ℕ) (key : I → ℕ) (addr : Fin m → ℕ)
    (small : ∀ i, v i < 2^d) (mono : StrictMono v)
    (left : ∀ i, ∃ j, f j = true ∧ key i = addr j)
    (right : ∀ j, f j = true → ∃ i, key i = addr j)
    (same : ∀ {j k}, f j = true → f k = true → addr j = addr k → j = k)
    (value : ∀ i j, key i = addr j → q j = v i) :
    Hits v (fun j => entry d (f j) (q j)) := by
  refine ⟨small,mono,?_,?_⟩
  · intro i
    obtain ⟨j,hj,e⟩ := left i
    refine ⟨j,by simp [entry,hj,value i j e],?_⟩
    intro k hk
    by_cases b : f k = true
    · obtain ⟨u,hu⟩ := right k b
      change entry d (f k) (q k) = _ at hk
      rw [entry,if_pos b,value u k hu] at hk
      have ui := mono.injective ((Rect.code_eq (small u) (small i)).mp hk).1
      exact same b hj (hu.symm.trans (by rw [ui,e]))
    · simp only [entry,if_neg b,vacant] at hk
      exact Bool.false_ne_true ((Rect.code_eq (Nat.two_pow_pos d) (small i)).mp hk).2.symm |>.elim
  · intro j
    by_cases b : f j = true
    · obtain ⟨i,e⟩ := right j b
      exact Or.inr ⟨i,by simp [entry,b,value i j e]⟩
    · exact Or.inl (if_neg b)

theorem Hits.permute (h : Hits v raw) (π : Equiv.Perm (Fin m)) :
    Hits v (raw ∘ π) where
  small := h.small
  mono := h.mono
  exactHit i := by
    obtain ⟨j,e,uniq⟩ := h.exactHit i
    refine ⟨π.symm j, by simp [e], fun k hk => π.injective ?_⟩
    rw [Equiv.apply_symm_apply]
    exact uniq _ hk
  sound j := h.sound (π j)

variable [Fintype I] (h : Hits v raw) (order : Monotone (Compare.value ∘ raw))

include h order in
theorem short {i : I} {j : Fin m} (eq : raw j = Rect.code d (v i) false) :
    j.val < Fintype.card I := by
  let cast (k : Fin (j.val+1)) : Fin m := k.castLE j.isLt
  have all (k : Fin (j.val+1)) : ∃ i, raw (cast k) = Rect.code d (v i) false := by
    refine (h.sound (cast k)).resolve_left (fun bad => ?_)
    have e := order (show cast k ≤ j from Nat.le_of_lt_succ k.isLt)
    rw [Function.comp_apply,Function.comp_apply,bad,eq,absent,present (h.small i)] at e
    exact (h.small i).not_ge e
  choose f hf using all
  have inj : Function.Injective f := by
    intro k l a
    have eq := (h.exactHit (f k)).unique (hf k)
      (show raw (cast l) = _ by rw [a]; exact hf l)
    exact Fin.ext (congrArg (@Fin.val m) eq)
  have u := Fintype.card_le_of_injective _ inj
  rwa [Fintype.card_fin] at u

include h order in
theorem position (i : I) : ∃ j : Fin m, j.val = Compact.rank i ∧
    raw j = Rect.code d (v i) false := by
  choose g hg using fun i => (h.exactHit i).exists
  have inc : StrictMono g := by
    intro i j lt
    by_contra! bad
    have e := order bad
    rw [Function.comp_apply,Function.comp_apply,hg,hg,present (h.small _),present (h.small _)] at e
    exact (h.mono lt).not_ge e
  let u := Fintype.orderIsoFinOfCardEq I rfl
  let f (j : Fin (Fintype.card I)) : Fin (Fintype.card I) :=
    ⟨(g (u j)).val,short h order (hg (u j))⟩
  have mono : StrictMono f := fun _ _ lt => inc (u.strictMono lt)
  have count : (Finset.univ : Finset (Fin (Fintype.card I))).card = Fintype.card I := by simp
  have hf := Finset.orderEmbOfFin_unique count (fun j => Finset.mem_univ (f j)) mono
  have hi := Finset.orderEmbOfFin_unique count (fun j => Finset.mem_univ (id j)) strictMono_id
  have e : f (u.symm i) = u.symm i := congrFun (hf.trans hi.symm) _
  have ee := congrArg Fin.val e
  simp only [f,u.apply_symm_apply] at ee
  exact ⟨g i,ee,hg i⟩

include h order in
theorem tail (j : Fin m) (off : Fintype.card I ≤ j.val) : raw j = vacant d := by
  refine (h.sound j).resolve_right ?_
  rintro ⟨i,e⟩
  exact off.not_gt (short h order e)

end Band
end Cuts
end Fourier.Staircase.Cauchy
