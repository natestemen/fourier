import Fourier.StaircaseWeightLocal
import Fourier.GridSlabs

/-!
# Signed physical runs at the two sides of the pivot

Each physical position belongs to a run. The character identity is for
the skew kernel on that run's own interval and includes the permutation
of pending partners. It holds separately before and after the batch.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Contents Contents.Reading Young Carrier.Circuit Strip Bands RectangleSchedule.UnitGrid

variable {n b k : ℕ}

def line (T : Slots n k) (A : Shape k) (d : Orientation) (i : ℕ) :=
  T.sub (Reading.offset d A.val i) (Reading.length d A.val i) (Reading.fits d A i)

theorem line_point (T : Slots n k) (A : Shape k) (d : Orientation) (i : ℕ)
    (l : Fin (Reading.length d A.val i)) :
    point (line T A d i) l = point T ((Reading.run d A i).slot l) :=
  Fin.ext (Nat.add_assoc _ _ _)

theorem block_cover (big : M ≤ b) (fit : n ≤ b) (side : Bool) (x : Fin n) :
    ∃ p : Key b, p.1 = side ∧ ∃ k : Fin (count n p), position p k = x := by
  have hw : 0 < b/M := Nat.div_pos big (by decide)
  have lt : x.val / (b/M) < slots b :=
    Nat.lt_succ_of_le (Nat.div_le_div_right (x.isLt.le.trans fit))
  let p : Key b := (side,⟨x.val / (b/M),lt⟩)
  have eq : p.2.val * (b/M) + x.val % (b/M) = x.val := Nat.div_add_mod' _ _
  have bound := Nat.mod_lt x.val hw
  exact ⟨p,rfl,⟨x.val % (b/M),by unfold count; omega⟩,Fin.ext eq⟩

theorem cover (big : M ≤ b) (fit : n ≤ b) (m : File n b)
    (full : ∀ p, ∃ a, m p = some a) (d : Bands.Bank.Directions (Key b))
    (side : Bool) (x : Fin n) :
    ∃ p : Key b, p.1 = side ∧ ∃ a, ∃ ha : m p = some a, ∃ j < ranks (b/M),
      ∃ i l, point (line (target m p a ha j) (diagram a.1 j) (d p j) i) l = x := by
  obtain ⟨y,rfl⟩ := (physical m side).surjective x
  obtain ⟨p,rfl,k,rfl⟩ := block_cover big fit side y
  obtain ⟨a,ha⟩ := full p
  obtain ⟨j,hj,u,rfl⟩ := locate a.1 (show count n p ≤ b/M from min_le_left _ _) k
  obtain ⟨i,l,eq⟩ := Reading.cover (d p j) (diagram a.1 j) u
  refine ⟨p,rfl,a,ha,j,hj,i,l,?_⟩
  rw [line_point]
  exact (congrArg (point (target m p a ha j)) eq).trans (translated m p a ha j u).symm

theorem cut_signed (s : Orientation) (m : File n b) (d : Bands.Bank.Directions (Key b))
    (v : GroupN n → ℂ) :
    Signed m d (atFile s m) ((branch m).left s (loaded d m v)) := by
  have h := loaded_signed d m v
  constructor
  · intro p ha
    rw [h.1 p ha,map_zero]
  intro p a ha j hj i g
  apply ((branch m).atBand_across s (embed n false p) (embed n true p) (b/M) a.1 j hj
    ((Reading.run (d p j) (diagram a.1 j) i).embed g) (loaded d m v)).trans
  exact (congrArg ((branch m).left s) (h.2 p a ha j hj i g)).trans (map_smul _ _ _)

theorem line_reach (r : Branch n) (T : Slots n k) (side : Bool) (j : ℕ)
    (h : ∀ x, T.offset ≤ x → x < T.offset+k → current r side x = j)
    (A : Shape k) (d : Orientation) (i : ℕ) :
    EqualReach (line T A d i).offset ((line T A d i).offset + Reading.length d A.val i)
      (if side then RectangleSchedule.UnitGrid.turn r.seam else r.seam) := by
  apply equal_reach _ _ _ j
  intro x hl hu
  have := Reading.fits d A i
  simp only [line, Slots.sub] at hl hu
  exact h x (by omega) (by omega)

theorem line_sign (m : File n b) (d : Bands.Bank.Directions (Key b))
    (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) (hj : j < ranks (b/M)) (i : ℕ) :
    let T := line (target m p a ha j) (diagram a.1 j) (d p j) i
    ∃ h, ∃ hh : h ≤ n, ∀ (s : Orientation) (v : (branch m).State s → ℂ),
      Signed m d (atFile s m) v → ∀ (g : GroupN (Reading.length (d p j) (diagram a.1 j).val i)),
        applyKernel (branch m) s p.1 (T.rowBand s hh g).kernel v =
          ((d p j).character g : ℂ) • v := by
  let T := target m p a ha j
  let U := line T (diagram a.1 j) (d p j) i
  have same := line_reach (branch m) T p.1 j (constant m p a ha j) (diagram a.1 j) (d p j) i
  obtain ⟨h,hh,act⟩ := physical_at (branch m) U p.1 same
  refine ⟨h,hh,fun s v signs g => ?_⟩
  apply (act s g v).symm.trans
  have sign := signs.2 p a ha j hj i g
  rw [carrier s m p a ha j] at sign
  simp only [U,line,Slots.anyCarrier,Slots.sub_perm]
  exact sign

/-- On the physical intervals, the two counted event sets are exactly
the nonempty run pairs of the appropriate sign in each region. -/
theorem encounters (m : File n b) (x y : Fin (slots b))
    (a : Index (count n (false,x))) (c : Index (count n (true,y)))
    (ha : m (false,x) = some a) (hc : m (true,y) = some c)
    (j k : ℕ) (hj : j < ranks (b/M)) (hk : k < ranks (b/M))
    (i : Fin (area a.1 j)) (l : Fin (area c.1 k)) (u v : ℕ) :
    let r := (point (target m _ a ha j) i).val
    let t := (point (target m _ c hc k) l).val
    ((⟨j,k,v,u⟩ : Crossing) ∈ region c.1 a.1 (ranks (b/M)) 0 ↔
      (r,t) ∈ (branch m).keys.before ∧
      0 < Reading.length (before (false,x) j) (diagram a.1 j).val u ∧
      0 < Reading.length (before (true,y) k) (diagram c.1 k).val v) ∧
    ((⟨k,j,u,v⟩ : Crossing) ∈ region a.1 c.1 (ranks (b/M)) 1 ↔
      (r,t) ∈ (branch m).keys.after ∧
      0 < Reading.length (after (false,x) j) (diagram a.1 j).val u ∧
      0 < Reading.length (after (true,y) k) (diagram c.1 k).val v) := by
  have rx : (branch m).keys.row (point (target m _ a ha j) i).val = j :=
    constant m _ a ha j _ (Nat.le_add_right _ _) (Nat.add_lt_add_left i.isLt _)
  have cy : (branch m).keys.col (point (target m _ c hc k) l).val = k :=
    constant m _ c hc k _ (Nat.le_add_right _ _) (Nat.add_lt_add_left l.isLt _)
  simp [in_region,Keys.before,Keys.after,List.mem_filter,RectangleSchedule.mem_cells,
    Keys.first,rx,cy,
    hj,hk, col_nonempty,row_nonempty,before,after,
    Reading.length,diagram]
  exact ⟨fun _ => and_comm, fun _ => Iff.rfl⟩

end Fourier.Staircase.Cut.Axes
