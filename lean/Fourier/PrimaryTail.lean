import Fourier.PrimaryPattern

/-!
# The canonical order of unmatched positions

Before the final column permutation the stream places pending names
in increasing order. An old name stays earlier than every later hit.
This identifies the permutation in the recorded assignment with the
permutation sorting its pending images, including an arbitrary old part.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.SignedInduction DiagramWindow InputStrip
variable {m n M k h t : ℕ}

def LateSorted (m : ℕ) (p : GroupN n) :=
  ∀ a b, m ≤ a → a < b → b < n → image p a < image p b

theorem run_suffix (start : m ≤ n) (len : M = m+k) (p : GroupN n) (u : Placement k h)
    (lo : M ≤ t) (hi : t < n+k) :
    image (Placement.run start len p u) t = image p (t-k) := by
  have kh : k ≤ h := by cases u <;> omega
  let a : Fin n := ⟨t-k,by omega⟩
  let b : Fin (n+h) := ⟨t,by omega⟩
  let D := Placement.flow start len u
  have ha : D.r 0 ≤ a.val := by simp only [D,Placement.flow,Placement.count_zero,a];omega
  have hb : b.val = a.val + D.r h - D.r 0 := by
    rw [D.finish]
    simp only [D,Placement.flow,Placement.count_zero,a,b];omega
  exact (image_at _ b).trans
    ((congrArg Fin.val (D.perm_suffix p a ha _ le_rfl b hb)).trans (image_at p a).symm)

theorem run_last (start : m ≤ n) (len : M = m+k) (p : GroupN n) (u : Placement k h)
    (lo : n+k ≤ t) (hi : t < n+h) :
    n ≤ image (Placement.run start len p u) t := by
  let D := Placement.flow start len u
  let b : Fin (n+h) := ⟨t,hi⟩
  let g := D.perm p h le_rfl
  rw [show image (Placement.run start len p u) t = (g b).val from image_at _ b]
  by_contra! bad
  let a : Fin n := ⟨(g b).val,bad⟩
  have e := D.initial_rank p h le_rfl a
  change (g.symm (a.castAdd h)).val = _ at e
  rw [show a.castAdd h = g b from rfl,Equiv.symm_apply_apply,D.finish] at e
  have := (p.symm a).isLt
  simp only [D,Placement.flow,Placement.count_zero,b] at e
  split at e <;> omega

theorem LateSorted.run {p : GroupN n} (sorted : LateSorted m p) (start : m ≤ n)
    (len : M = m+k) (u : Placement k h) : LateSorted M (Placement.run start len p u) := by
  intro a b lo ab hi
  have kh : h = k ∨ h = k+1 := by cases u <;> omega
  have small : a < n+k := by omega
  rw [run_suffix _ _ _ _ lo small]
  by_cases e : b < n+k
  · rw [run_suffix _ _ _ _ (lo.trans ab.le) e]
    exact sorted _ _ (by omega) (by omega) (by omega)
  · exact (image_lt p (by omega : a-k < n)).trans_le (run_last _ _ _ _ (by omega) hi)

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.Cut Young.SignedInduction DiagramWindow InputStrip Edge
variable {g : Geometry} {i j q r m k : ℕ}
    (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

theorem stage_sorted (hi : i ≤ r) (z : (x.stage s hj i hi).Index) :
    LateSorted (x.old i).card ((x.stage s hj i hi).perm z) := by
  induction i with
  | zero =>
    intro a b _ lt _
    change image (1 : GroupN x.live.card) a < image (1 : GroupN x.live.card) b
    rw [image_id];exact lt
  | succ i ih =>
    let u : (x.stage s hj i (Nat.le_of_lt hi)).Index × Placement (x.oldLength i) (x.active i) := z
    exact (ih (Nat.le_of_lt hi) u.1).run (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) u.2

def tailSlots (b : Mask m k) (i : Fin k) := base b ((tailBand m k).slot i)

theorem tail_move (b : Mask m k) (p : GroupN (m+k)) (i : Fin k) :
    tailSlots (move p b) i = p (tailSlots b i) := move_pending _ _ _ (tail_late _)

theorem tail_rename (b : Mask m k) (p : GroupN k) (i : Fin k) :
    tailSlots (rename ((tailBand m k).embed p) b) i = tailSlots b (p i) := by
  rw [tailSlots,base_rename (tail_fixed _),Equiv.Perm.mul_apply]
  exact congrArg (base b) (Equiv.Perm.extendDomain_apply_image _
    (Equiv.ofInjective (tailBand m k).slot (tailBand m k).inj) _)

theorem tail_sorted (z : x.Choices s hj) :
    StrictMono (fun i => tailSlots (x.record s hj z) (z.2⁻¹ i)) := by
  intro a b ab
  have eq (i : Fin (g.capacity (col j))) :
      (tailSlots (x.record s hj z) (z.2⁻¹ i)).val =
        image ((x.stage s hj r le_rfl).perm z.1) ((x.old r).card+i.val) := by
    rw [record,tail_rename,show z.2 (z.2⁻¹ i) = i from z.2.apply_symm_apply i,tailSlots,base_readMask _ _
      ((x.stage s hj r le_rfl).sorted z.1),← image_at,image_recast]
    rfl
  rw [Fin.lt_def,eq,eq]
  have := x.length_eq s hj
  exact x.stage_sorted s hj _ _ _ _ (by omega) (by omega) (by omega)

end Fourier.RectangleSchedule.Geometry.ColumnStart
