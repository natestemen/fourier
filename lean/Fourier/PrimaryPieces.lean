import Fourier.PrimaryPhysical

/-!
# Splitting signed runs at the public scale

A line of unknown true length has one slot per public piece, each of
width at most z. The number of pieces is determined by its harmonic
cap. The signed restriction to every piece follows from the physical
run character, with the original relative phase unchanged.
-/

noncomputable section
namespace Fourier.Primary
open Young Secondary Carrier.Circuit Strip Equiv

variable {N a b c n z : ℕ} {X : Type} {D : Action N X} {v : X → ℂ}
  {σ : Orientation} {xs ys : List ℕ}

inductive Chain (D : Action N X) (σ : Orientation) (v : X → ℂ) : ℕ → List ℕ → ℕ → Prop
  | nil (a : ℕ) : Chain D σ v a [] a
  | cons {a n xs b} (h : SignedAt D a n σ v) (t : Chain D σ v (a+n) xs b) :
      Chain D σ v a (n :: xs) b

theorem Chain.append (p : Chain D σ v a xs b) (q : Chain D σ v b ys c) :
    Chain D σ v a (xs ++ ys) c := by
  induction p with
  | nil => exact q
  | cons h _ ih => exact .cons h (ih q)

theorem Chain.sum (p : Chain D σ v a xs b) : a + xs.sum = b := by
  induction p with
  | nil => rfl
  | cons h _ ih => rw [List.sum_cons,← Nat.add_assoc,ih]

theorem restrict {i k : ℕ} (h : SignedAt D a n σ v) (cap : i+k ≤ n) :
    SignedAt D (a+i) k σ v := by
  obtain ⟨f,h⟩ := h
  refine ⟨by omega,fun g => ?_⟩
  rw [← Benes.put_put f cap,h]
  have sign : Perm.sign (Benes.put i cap g) = Perm.sign g := by
    let I := StripSeed.band i n k cap
    exact Perm.sign_extendDomain _ (Equiv.ofInjective I.slot I.inj)
  cases σ <;> simp [Orientation.character,sign]

def pieceCount (z cap : ℕ) := (cap + z - 1) / z
def parts (z count n : ℕ) := (List.range count).map (Secondary.size n z)
def pieces (z cap n : ℕ) := parts z (pieceCount z cap) n

theorem piece_bounds (pos : 0 < z) (cap : ℕ) :
    cap ≤ pieceCount z cap*z ∧ pieceCount z cap*z ≤ cap + z := by
  have r := Nat.mod_lt (cap+z-1) pos
  have d := Nat.mod_add_div (cap+z-1) z
  rw [Nat.mul_comm z] at d
  unfold pieceCount
  omega

theorem pieces_small {cap k : ℕ} (h : k ∈ pieces z cap n) : k ≤ z := by
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
  exact min_le_left _ _

@[simp] theorem pieces_length (z cap n : ℕ) : (pieces z cap n).length = pieceCount z cap := by
  simp [pieces,parts]

theorem parts_sum (z k n : ℕ) : (parts z k n).sum = min n (k*z) := by
  induction k with
  | zero => simp [parts]
  | succ k ih =>
    rw [show parts z (k+1) n = parts z k n ++ [Secondary.size n z k] by simp [parts,List.range_succ],
      List.sum_append,ih,List.sum_singleton,next]

theorem pieces_sum {cap : ℕ} (pos : 0 < z) (hn : n ≤ cap) : (pieces z cap n).sum = n := by
  rw [pieces,parts_sum,min_eq_left (hn.trans (piece_bounds pos cap).1)]

theorem piece_chain {cap : ℕ} (h : SignedAt D a n σ v) (pos : 0 < z) (hn : n ≤ cap) :
    Chain D σ v a (pieces z cap n) (a+n) := by
  have partial' (k : ℕ) : Chain D σ v a (parts z k n) (a + min n (k*z)) := by
    induction k with
    | zero => simp [parts];exact .nil _
    | succ k ih =>
      rw [show parts z (k+1) n = parts z k n ++ [Secondary.size n z k] by simp [parts,List.range_succ],
        ← next,← Nat.add_assoc]
      exact ih.append (.cons (restrict h (by rw [next];exact min_le_left _ _)) (.nil _))
  have p := partial' (pieceCount z cap)
  rwa [min_eq_left (hn.trans (piece_bounds pos cap).1)] at p

end Fourier.Primary
