import Fourier.StaircaseExchange

/-!
# Public side capacities through a virtual cut

The number of padded names in the combinatorial proof is the same
on the two sides. The extra names beyond the two independently rounded
public sizes have width zero for every matching. They need no recursive
operations. The same two limits work at both exceptional ties.
-/

namespace Fourier.Staircase.Exchange
open Secondary Contents Young
open Young.Cut.Panel (Plan)
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

variable {b w j N : ℕ} {P : Plan N} {A : Shapes P w j}

def pad (x b w : ℕ) (d : Bool) := (if d then b-x else x) / w + 1

theorem pad_left (x b w : ℕ) : pad x b w false = x/w+1 := rfl
theorem pad_right (x b w : ℕ) : pad x b w true = (b-x)/w+1 := rfl

theorem pad_le {x : ℕ} (hx : x ≤ b) (w : ℕ) (d : Bool) :
    pad x b w d ≤ b/w+1 := by
  rw [pad]
  apply Nat.succ_le_succ
  apply Nat.div_le_div_right
  split <;> omega

theorem pad_sum {x : ℕ} (hx : x ≤ b) (hw : 0 < w) :
    pad x b w false + pad x b w true ≤ b/w+2 :=
  (two_sides hx hw).2.2

def Within (x b : ℕ) (P : Plan N) := P.x ≤ x ∧ P.y ≤ b-x

theorem Within.blocks {x : ℕ} (hx : x ≤ b) (hw : 0 < w) (inside : Within x b P)
    (d : Bool) : sideSize P d ≤ w * pad x b w d := by
  cases d
  · exact inside.1.trans (two_sides hx hw).1
  · exact inside.2.trans (two_sides hx hw).2.1

theorem Within.zero {x : ℕ} (hx : x ≤ b) (hw : 0 < w) (inside : Within x b P)
    (i : Chunks.Key j) (off : pad x b w i.1 ≤ i.2.val) : Chunks.amount P w i = 0 := by
  have h := (inside.blocks hx hw i.1).trans (Nat.mul_le_mul_left _ off)
  rw [Nat.mul_comm] at h
  simp [Chunks.amount,size,Nat.sub_eq_zero_of_le h]

theorem Within.none {x : ℕ} (hx : x ≤ b) (hw : 0 < w) (inside : Within x b P)
    (i : Chunks.Key j) (off : pad x b w i.1 ≤ i.2.val) (l : ℕ) :
    volume A (Chunks.tag i l) = 0 := by
  simp only [volume,Chunks.tag,dif_pos i.2.isLt]
  exact Nat.eq_zero_of_le_zero ((Reading.slice_le _ _ _ _).trans_eq
    ((A i.1 i.2).property.trans (inside.zero hx hw i off)))

theorem width_sublist {l k : List Slot} (w : Slot → ℕ) (sub : l.Sublist k) :
    width w l ≤ width w k := by
  induction sub with
  | slnil => exact le_rfl
  | cons _ _ ih => rw [width_cons]; exact ih.trans (Nat.le_add_left _ _)
  | cons₂ _ _ ih => rw [width_cons,width_cons]; exact Nat.add_le_add_left ih _

theorem rows_sublist {xs ys : List ℕ} (sub : xs.Sublist ys) (d : Bool) (cs : List ℕ) :
    (rows d cs xs).Sublist (rows d cs ys) := by
  induction cs with
  | nil => exact .slnil
  | cons c cs ih => exact (sub.map (Slot.mk d c)).append ih

theorem tie_width {s z : ℕ} {t : Job} (cov : Covers P s j (volume A))
    (ht : t ∈ sweep (primary w z s) j) (same : t.virtual) :
    width (volume A) t.xs ≤ P.x ∧ width (volume A) t.ys ≤ P.y := by
  have mem : exception t ∈ (exceptions (sweep (primary w z s) j)).map exception :=
    List.mem_map.mpr ⟨t,List.mem_filter.mpr ⟨ht,same⟩,rfl⟩
  rw [two_primary,List.mem_cons,List.mem_singleton] at mem
  have low : (below w z s).Sublist (List.range s) := List.filter_sublist
  have high : (above w z s).Sublist (List.range s) :=
    List.filter_sublist.trans List.filter_sublist
  rw [← cov.first,← cov.second]
  rcases mem with h|h
  · simp only [exception,Prod.mk.injEq] at h
    rw [h.1,h.2.1]
    exact ⟨width_sublist _ (rows_sublist low _ _),width_sublist _ (rows_sublist low _ _)⟩
  · simp only [exception,Prod.mk.injEq] at h
    rw [h.1,h.2.1]
    exact ⟨width_sublist _ (rows_sublist high _ _),width_sublist _ (rows_sublist high _ _)⟩

theorem Within.tie {s z x : ℕ} {t : Job} (cov : Covers P s j (volume A))
    (inside : Within x b P) (ht : t ∈ sweep (primary w z s) j)
    (same : t.virtual) (fit : t.Fits A) : Within x b (t.plan A fit) := by
  obtain ⟨l,r⟩ := tie_width cov ht same
  obtain ⟨a,c⟩ := Job.sizes fit
  exact ⟨a.trans_le (l.trans inside.1),c.trans_le (r.trans inside.2)⟩

theorem Within.active {x : ℕ} {g h : Geometry} {q r : ℕ} {Z : Plan r}
    (a : g.Opposite r q) (m : g.OpenInput r q)
    (e : Exchanged g h Z q) (hl : g.left = h.left)
    {R : Plan (h.left.card+h.rest q 0)} (ranks : RowPlan g Z R)
    (inside : Within x b R) : Within x b (Inbound.active m hl Z) := by
  obtain ⟨l,r⟩ := board_caps a m e hl ranks
  exact ⟨l.trans inside.1,r.trans inside.2⟩

end Fourier.Staircase.Exchange
