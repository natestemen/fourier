import Fourier.PrimaryMixed

/-!
# Transport of both signed words to the output port

The stable interval permutation conjugates every piece subgroup
to its new location in increasing order. No scalar occurs during
this transport, including on the sign representation.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Carrier.Circuit Strip

variable {N a b c d : ℕ} {X : Type} {D : Action N X} {σ : Orientation} {v : X → ℂ}
  {xs ys : List ℕ}

theorem Chain.cut (h : Chain D σ v a (xs ++ ys) c) (len : a + xs.sum = b) :
    Chain D σ v a xs b ∧ Chain D σ v b ys c := by
  induction xs generalizing a with
  | nil =>
    simp only [List.sum_nil,Nat.add_zero] at len
    subst b
    exact ⟨.nil _,h⟩
  | cons n xs ih =>
    rw [List.cons_append] at h
    cases h with
    | cons head tail =>
      rw [List.sum_cons,← Nat.add_assoc] at len
      obtain ⟨l,r⟩ := ih tail len
      exact ⟨.cons head l,r⟩

theorem Chain.shift (law : Law D) (h : Chain D σ v a xs b) (p : GroupN N)
    (fit : d + xs.sum ≤ N)
    (perm : ∀ i : Fin N, ∀ j : ℕ, j < xs.sum → i.val = a+j → (p i).val = d+j) :
    Chain D σ (D p v) d xs (d + xs.sum) := by
  induction h generalizing d with
  | nil => exact .nil _
  | @cons a n xs c head tail ih =>
    rw [List.sum_cons,← Nat.add_assoc] at fit ⊢
    simp only [List.sum_cons] at perm
    obtain ⟨ha,head⟩ := head
    have hd : d+n ≤ N := by omega
    refine .cons ⟨hd,fun g => ?_⟩ (ih fit ?_)
    · have eq := put_natural ha hd p
        (fun i j e => perm i j.val (by omega) e) g
      rw [law.mul,eq,← law.mul,head,map_smul]
    · intro i j hj e
      exact (perm i (n+j) (by omega) (by omega)).trans (by omega)

theorem Chain.exchange (law : Law D) (P : Plan N)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    (h : Chain D σ v P.a (xs ++ ys) P.c) :
    Chain D σ (D P.perm v) P.a (ys ++ xs) P.c := by
  have := P.ab
  have := P.bc
  have := P.fit
  unfold Plan.x at hx
  unfold Plan.y at hy
  obtain ⟨l,r⟩ := h.cut (b := P.b) (by omega)
  have left := l.shift law P.perm (d := P.a+ys.sum) (by omega) (by
    intro i j hj e
    rw [P.at_slot]
    unfold Plan.x Plan.y
    split_ifs <;> omega)
  have right := r.shift law P.perm (d := P.a) (by omega) (by
    intro i j hj e
    rw [P.at_slot]
    unfold Plan.x Plan.y
    split_ifs <;> omega)
  rw [show P.a+ys.sum+xs.sum = P.c from by omega] at left
  exact right.append left

end Fourier.Primary
