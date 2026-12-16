import Fourier.SweepCell

/-!
# Cutting the physical singleton computation at an arbitrary column

Later deletion ranks are spectators when an earlier block runs.
The cut is a bijection of the actual mask registers. Packing performs
the same permutation, including the prefix action, before or after the
split. The two suffixes compose on every input, including entangled
superpositions of the matching and tableau registers.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut
open Contents SignedInduction.Stream

variable {n k l N : ℕ}

def splice (n k : ℕ) : (l : ℕ) → Mask (n+k) l × Mask n k ≃ Mask n (k+l)
  | 0 => Equiv.uniqueProd (Mask n k) Unit
  | l+1 => (Equiv.prodAssoc _ _ _).trans
      (Equiv.prodCongr (finCongr (congrArg Nat.succ (Nat.add_assoc n k l))) (splice n k l))

theorem splice_next (i : Fin (n+k+l+1)) (a : Mask (n+k) l) (b : Mask n k) :
    splice n k (l+1) ((i,a),b) =
      (Fin.cast (congrArg Nat.succ (Nat.add_assoc n k l)) i, splice n k l (a,b)) := rfl

private theorem pack_congr {a b : ℕ} (he : a = b) (i : Fin (a+1)) (p : GroupN a) :
    recast (congrArg Nat.succ he) (cycle i * fixLast p) =
      cycle (Fin.cast (congrArg Nat.succ he) i) * fixLast (recast he p) := by
  subst b
  rfl

theorem pack_splice (a : Mask (n+k) l) (b : Mask n k) (p : GroupN n) :
    pack n (k+l) (splice n k l (a,b),p) =
      recast (Nat.add_assoc n k l) (pack (n+k) l (a,pack n k (b,p))) := by
  induction l with
  | zero =>
    cases a
    rfl
  | succ l ih =>
    obtain ⟨i,a⟩ := (show Fin (n+k+l+1) × Mask (n+k) l from a)
    rw [splice_next]
    change pack n (k+l+1) _ = recast (congrArg Nat.succ (Nat.add_assoc n k l))
      (pack (n+k) (l+1) ((i,a),pack n k (b,p)))
    rw [pack_succ, pack_succ, ih, pack_congr]

theorem base_splice (a : Mask (n+k) l) (b : Mask n k) :
    base (splice n k l (a,b)) = recast (Nat.add_assoc n k l)
      (base a * Prefix.embed (base b) l) := by
  rw [base,pack_splice,pack_mul a]
  rfl

def firstBlock (x : Space n (k+l)) : Space (n+k) l :=
  fun a => suffix n k (fun b => x (splice n k l (a,b)))

private theorem sweep_congr {a b : ℕ} (e : a = b)
    (x : Fin (a+1) → Label a → ℂ) (y : Fin (b+1) → Label b → ℂ)
    (he : ∀ i t, x i t = y (Fin.cast (congrArg Nat.succ e) i) (e ▸ t))
    (u : Label (a+1)) :
    Grid.sweep a x u = Grid.sweep b y ((show a+1 = b+1 from congrArg Nat.succ e) ▸ u) := by
  subst b
  rw [show x = y from funext fun i => funext (he i)]

theorem suffix_splice (x : Space n (k+l)) (u : Label (n+k+l)) :
    suffix (n+k) l (firstBlock x) u = sweepAt (Nat.add_assoc n k l) x u := by
  induction l with
  | zero => rfl
  | succ l ih =>
    change suffix (n+k) (l+1) _ _ = sweepAt (M := n) (r := k+l+1) (Nat.add_assoc n k (l+1)) x u
    rw [sweepAt,suffix,suffix]
    apply sweep_congr (Nat.add_assoc n k l)
    intro i t
    exact ih (fun a => x (Fin.cast (congrArg Nat.succ (Nat.add_assoc n k l)) i,a)) t

def undoBlock (y : Space (n+k) l) : Space n (k+l) :=
  fun a => let z := (splice n k l).symm a
           reverse n k (y z.1) z.2

theorem first_undo (y : Space (n+k) l) : firstBlock (undoBlock y) = y := by
  funext a
  simp only [firstBlock, undoBlock, Equiv.symm_apply_apply, suffix_reverse]

theorem undo_first (x : Space n (k+l)) : undoBlock (firstBlock x : Space (n+k) l) = x := by
  funext a
  obtain ⟨⟨b,c⟩,rfl⟩ := (splice n k l).surjective a
  simp only [undoBlock,firstBlock,Equiv.symm_apply_apply,reverse_suffix]

theorem first_parseval (x y : Space n (k+l)) :
    (∑ a : Mask (n+k) l, ∑ t, conj (firstBlock x a t) * firstBlock y a t) =
      ∑ b, ∑ u, conj (x b u) * y b u := by
  rw [← Equiv.sum_comp (splice n k l), Fintype.sum_prod_type]
  exact Finset.sum_congr rfl fun _ _ => suffix_parseval _ _

end Fourier.Young.Cut
