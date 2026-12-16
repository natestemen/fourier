import Fourier.PermutationBank

/-!
# From the actual bit words to permutation labels

Coordinates outside a bank are arbitrary spectators. With those fixed,
the legal outputs are in bijection with the permutations of the size
stored there. The bijection uses the earlier-image rank at each position.
-/

namespace Fourier.CliffordT.Digit
open Boolean Boolean.Compare Boolean.Arithmetic Equiv

def binary : (m : ℕ) → ℕ → Bits m
  | 0,_ => Fin.elim0
  | m+1,r => Fin.cons (α := fun _ => Bool) (decide (r%2 = 1)) (binary m (r/2))

theorem binary_value (m r : ℕ) (h : r < 2^m) : value (binary m r) = r := by
  induction m generalizing r with
  | zero =>
    have : r = 0 := by simpa using h
    subst r
    rfl
  | succ m ih =>
    rw [pow_succ] at h
    have e : binary (m+1) r ∘ Fin.succ = binary m (r/2) := by funext i; simp [binary]
    rw [value_first,e,ih _ (by omega),binary,Fin.cons_zero]
    by_cases t : r%2 = 1 <;> simp [t] <;> omega

theorem value_injective {m : ℕ} : Function.Injective (value (w := m)) := by
  intro x y h
  induction m with
  | zero => funext i; exact Fin.elim0 i
  | succ m ih =>
    rw [value_first,value_first y] at h
    have e : x 0 = y 0 ∧ value (x ∘ Fin.succ) = value (y ∘ Fin.succ) := by
      cases hx : x 0 <;> cases hy : y 0 <;> simp [hx,hy] at h ⊢ <;> omega
    funext i
    cases i using Fin.cases with
    | zero => exact e.1
    | succ i => exact congrFun (ih e.2) i

noncomputable section
namespace Bank

variable {n m s : ℕ} (a : Bank n m s)

def Outside (x y : Bits n) : Prop := ∀ i, (¬∃ j, a.slots j = i) → x i = y i

theorem outside_refl (x : Bits n) : a.Outside x x := fun _ _ => rfl

theorem outside_size {x y : Bits n} (h : a.Outside x y) : a.size x = a.size y := by
  have e : x ∘ a.sizeWord = y ∘ a.sizeWord :=
    funext fun i => h _ (by rintro ⟨j,hj⟩; exact a.apart i j hj.symm)
  rw [size,size,e]

theorem ext_of_outside {x y : Bits n} (h : a.Outside x y)
    (eq : ∀ i, (a.request i).rank x = (a.request i).rank y) : x = y := by
  funext j
  by_cases t : ∃ i, a.slots i = j
  · obtain ⟨⟨i,l⟩,rfl⟩ := t
    exact congrFun (value_injective (eq i)) l
  · exact h j t

def put (x : Bits n) (d : Factorial.Bank (a.size x) s) : Bits n :=
  Function.extend a.slots (fun t => binary m (d t.1).val t.2) x

theorem put_digit (x : Bits n) (d : Factorial.Bank (a.size x) s) (i : Fin s) :
    (a.request i).rank (a.put x d) = (d i).val := by
  have e : a.put x d ∘ (a.request i).digit = binary m (d i).val :=
    funext fun j => a.slots.injective.extend_apply
      (fun t => binary m (d t.1).val t.2) x (i,j)
  have le : (d i).val < 2^m :=
    (d i).isLt.trans_le ((Factorial.radix_le _ _).trans a.fits)
  rw [Request.rank,e,binary_value _ _ le]

theorem outside_put (x : Bits n) (d : Factorial.Bank (a.size x) s) : a.Outside (a.put x d) x :=
  fun _ hi => Function.extend_apply' _ _ _ hi

def encode (x : Bits n) (g : Perm (Fin (a.size x))) : Bits n :=
  a.put x (Factorial.bankEquiv (a.size_le x) g)

theorem outside_encode (x : Bits n) (g : Perm (Fin (a.size x))) : a.Outside (a.encode x g) x :=
  a.outside_put _ _

theorem size_encode (x : Bits n) (g : Perm (Fin (a.size x))) : a.size (a.encode x g) = a.size x :=
  a.outside_size (a.outside_encode x g)

theorem encode_rank (x : Bits n) (g : Perm (Fin (a.size x))) (i : Fin s) :
    (a.request i).rank (a.encode x g) =
      (Factorial.bankEquiv (a.size_le x) g i).val := a.put_digit _ _ _

theorem encode_legal (x : Bits n) (g : Perm (Fin (a.size x))) : a.Legal (a.encode x g) := by
  intro i
  rw [encode_rank,size_encode]
  exact (Factorial.bankEquiv (a.size_le x) g i).isLt

theorem encode_injective (x : Bits n) : Function.Injective (a.encode x) := by
  intro g h e
  apply (Factorial.bankEquiv (a.size_le x)).injective
  funext i
  apply Fin.ext
  rw [← encode_rank,← encode_rank,e]

theorem encode_surjective (x y : Bits n) (h : a.Outside y x) (g : a.Legal y) :
    ∃ σ, a.encode x σ = y := by
  have cap (i : Fin s) : (a.request i).rank y < Factorial.radix (a.size x) i := by
    rw [← a.outside_size h]
    exact g i
  let d : Factorial.Bank (a.size x) s := fun i => ⟨_,cap i⟩
  obtain ⟨σ,hσ⟩ := (Factorial.bankEquiv (a.size_le x)).surjective d
  refine ⟨σ,a.ext_of_outside (fun i hi => (a.outside_encode x σ i hi).trans (h i hi).symm) ?_⟩
  intro i
  rw [encode_rank,hσ]

theorem exists_unique_iff (x y : Bits n) :
    (∃! σ, a.encode x σ = y) ↔ a.Outside y x ∧ a.Legal y := by
  constructor
  · rintro ⟨σ,rfl,_⟩
    exact ⟨a.outside_encode _ _,a.encode_legal _ _⟩
  · rintro ⟨h,g⟩
    obtain ⟨σ,rfl⟩ := a.encode_surjective x y h g
    exact ⟨σ,rfl,fun _ he => a.encode_injective x he⟩

/-- On a genuine letter the emitted zero-based digit is precisely the
number of strictly earlier images smaller than the current one. -/
theorem actual_digit (x : Bits n) (g : Perm (Fin (a.size x))) (i : Fin s)
    (hi : i.val < a.size x) :
    (a.request i).rank (a.encode x g) =
      (Factorial.smaller g ⟨i.val,hi⟩ ⟨i.val,hi⟩).card := by
  rw [encode_rank]
  change (Factorial.pad (s := s) (Factorial.digits g) i).val = _
  rw [Factorial.pad,dif_pos hi]
  rfl

theorem padded_digit (x : Bits n) (g : Perm (Fin (a.size x))) (i : Fin s)
    (hi : a.size x ≤ i.val) : (a.request i).rank (a.encode x g) = 0 := by
  rw [encode_rank]
  change (Factorial.pad (s := s) (Factorial.digits g) i).val = _
  rw [Factorial.pad,dif_neg hi.not_gt]

end Bank
end
end Fourier.CliffordT.Digit
