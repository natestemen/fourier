import Fourier.ComparatorNetwork

/-!
# Correctness of odd-even merging by arbitrary key thresholds

For a fixed threshold a sorted run is a prefix of accepted records
followed by a suffix of rejected records. The two recursive calls receive
the ceiling and floor halves of each prefix. The final pair layer brings
those two lengths back into register, even with repeated equal keys.
-/

namespace Fourier.Comparator
variable {I : Type*} (key : I → ℤ) (c : ℤ)

def Cut (w : Address) (v : ℕ → I) (n a : ℕ) :=
  ∀ i < n, key (v (w i)) ≤ c ↔ i < a

theorem stitch_cut {w : Address} (hw : Function.Injective w) (v : ℕ → I)
    {n a b : ℕ} (hn : 0 < n) (he : 2*(n/2) = n) (ha : a ≤ n) (hb : b ≤ n)
    (lo : Cut key c (even w) v n ((a+1)/2+(b+1)/2))
    (hi : Cut key c (odd w) v n (a/2+b/2)) :
    Cut key c w (run key (stitch w (n-1)) v) (2*n) (a+b) := by
  unfold Cut even at lo
  unfold Cut odd at hi
  intro i h
  by_cases first : i = 0
  · subst i
    rw [stitch_outside key v hw (Or.inl rfl)]
    have := lo 0 hn
    simp only [mul_zero] at this
    omega
  by_cases last : i = 2*(n-1)+1
  · subst i
    rw [stitch_outside key v hw (Or.inr (by omega)),hi _ (by omega)]
    have eq : a = n ∧ b = n → n-1 < a/2+b/2 := by rintro ⟨rfl,rfl⟩; omega
    omega
  have mid : (∃ k < n-1, i = 2*k+1) ∨ (∃ k < n-1, i = 2*k+2) := by
    by_cases parity : i % 2 = 0
    · exact Or.inr ⟨i/2-1,by omega,by omega⟩
    · exact Or.inl ⟨i/2,by omega,by omega⟩
  rcases mid with ⟨k,hk,rfl⟩|⟨k,hk,rfl⟩
  · rw [(stitch_at key v hw hk c).1,hi _ (by omega),
      show 2*k+2 = 2*(k+1) by omega,lo _ (by omega)]
    omega
  · rw [(stitch_at key v hw hk c).2,hi _ (by omega),
      show 2*k+2 = 2*(k+1) by omega,lo _ (by omega)]
    omega

theorem odd_fixed {w : Address} (hw : Function.Injective w) (v : ℕ → I) (h i : ℕ) :
    run key (merge h (even w)) v (odd w i) = v (odd w i) :=
  outside key _ (merge_support _ _) _ (fun _ _ => hw.ne (by omega))

theorem even_fixed {w : Address} (hw : Function.Injective w) (v : ℕ → I) (h i : ℕ) :
    run key (merge h (odd w)) v (even w i) = v (even w i) :=
  outside key _ (merge_support _ _) _ (fun _ _ => hw.ne (by omega))

def upper (w : Address) (n i : ℕ) := w (n+i)

theorem merge_cut (h : ℕ) {w : Address} (hw : Function.Injective w) (v : ℕ → I)
    {a b : ℕ} (ha : a ≤ 2^h) (hb : b ≤ 2^h)
    (lo : Cut key c w v (2^h) a) (hi : Cut key c (upper w (2^h)) v (2^h) b) :
    Cut key c w (run key (merge h w) v) (2*2^h) (a+b) := by
  induction h generalizing w v a b with
  | zero =>
    have e := lo 0 (by decide)
    have f := hi 0 (by decide)
    simp only [upper,pow_zero,Nat.add_zero] at e f ha hb
    intro i hh
    simp only [pow_zero] at hh
    rw [merge,run,run]
    interval_cases i
    · rw [left,e,f]; omega
    · rw [right,e,f]; omega
  | succ h ih =>
    rw [merge,append,append]
    apply stitch_cut key c hw _ (by positivity) (by rw [pow_succ]; omega) ha hb
    · have e := ih (even_inj hw) v (a := (a+1)/2) (b := (b+1)/2)
        (by rw [pow_succ] at ha; omega) (by rw [pow_succ] at hb; omega)
        (by
          intro i hi'
          rw [even,lo _ (by rw [pow_succ]; omega)]
          omega)
        (by
          intro i hi'
          rw [upper,even,show 2*(2^h+i) = 2^(h+1)+2*i by rw [pow_succ]; omega]
          exact (hi (2*i) (by rw [pow_succ]; omega)).trans (by omega))
      intro i h'
      rw [even_fixed key hw]
      exact e i (by rw [pow_succ] at h'; omega)
    · have e := ih (odd_inj hw) (run key (merge h (even w)) v)
        (a := a/2) (b := b/2)
        (by rw [pow_succ] at ha; omega) (by rw [pow_succ] at hb; omega)
        (by
          intro i hi'
          rw [odd_fixed key hw,odd,lo _ (by rw [pow_succ]; omega)]
          omega)
        (by
          intro i hi'
          rw [upper,odd_fixed key hw,odd,
            show 2*(2^h+i)+1 = 2^(h+1)+(2*i+1) by rw [pow_succ]; omega]
          exact (hi (2*i+1) (by rw [pow_succ]; omega)).trans (by omega))
      intro i h'
      exact e i (by rw [pow_succ] at h'; omega)

end Fourier.Comparator
