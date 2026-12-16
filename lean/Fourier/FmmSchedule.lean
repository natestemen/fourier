import Fourier.Moments
import Mathlib.Data.Fintype.Option

/-!
# The dyadic box schedule

A far tag carries a level, an orientation and a magnitude bit. The last
level is harmless padding. No box index is part of a descriptor. Both
directions select one partner box, and the relation on the entire grid
is a disjoint union of complete rectangles of controlled aspect ratio.
-/

namespace Fourier.Fmm
open FiniteExterior Layout

abbrev Band (d : ℕ) := Fin d × Bool × Bool
abbrev Tag (d : ℕ) := Option (Bool ⊕ Band d)

theorem card_bands (d : ℕ) : Fintype.card (Band d) = 4*d := by
  simp [Band,Fintype.card_prod]
  omega

theorem card_tags (d : ℕ) : Fintype.card (Tag d) = 4*d+3 := by
  rw [Fintype.card_option,Fintype.card_sum,Fintype.card_bool,card_bands]
  omega

theorem slots (a : Plan) : Fintype.card (Tag a.d) ≤ a.J := by
  rw [card_tags]
  exact le_trans (Nat.le_succ _) (ceilLog_cover _)

def box (x i : ℕ) := x / 2^i

theorem box_next (x i : ℕ) : box x (i+1) = box x i / 2 := by
  rw [box,box,pow_succ,Nat.div_div_eq_div_mul]

theorem box_top {d x : ℕ} (h : x < 2^d) : box x d = 0 := Nat.div_eq_of_lt h

def Far (x y i : ℕ) := box y i + 2 ≤ box x i ∨ box x i + 2 ≤ box y i

instance (x y i : ℕ) : Decidable (Far x y i) := by unfold Far; infer_instance

theorem far_down {x y r t : ℕ} (h : Far x y t) (hrt : r ≤ t) : Far x y r := by
  induction t,hrt using Nat.le_induction with
  | base => exact h
  | succ t _ ih =>
    apply ih
    unfold Far at *
    rw [box_next,box_next] at h
    omega

theorem not_top {x y d : ℕ} (hx : x < 2^d) (hy : y < 2^d) : ¬Far x y d := by
  rw [Far,box_top hx,box_top hy]
  decide

def coarsest (d x y : ℕ) := Nat.findGreatest (Far x y) d

theorem coarsest_spec {x y d : ℕ} (hx : x < 2^d) (hy : y < 2^d) (h : Far x y 0) :
    coarsest d x y < d ∧ Far x y (coarsest d x y) ∧ ¬Far x y (coarsest d x y + 1) := by
  have e : Far x y (coarsest d x y) := Nat.findGreatest_spec (Nat.zero_le _) h
  have le : coarsest d x y ≤ d := Nat.findGreatest_le _
  have ne : coarsest d x y ≠ d := fun h' => not_top hx hy (h' ▸ e)
  exact ⟨lt_of_le_of_ne le ne,e,Nat.findGreatest_is_greatest (Nat.lt_succ_self _)
    (lt_of_le_of_ne le ne)⟩

theorem last_far_unique {x y i j : ℕ} (hi : Far x y i) (hi' : ¬Far x y (i+1))
    (hj : Far x y j) (hj' : ¬Far x y (j+1)) : i = j := by
  rcases lt_trichotomy i j with h|h|h
  · exact (hi' (far_down hj h)).elim
  · exact h
  · exact (hj' (far_down hi h)).elim

namespace Band
variable {d x y : ℕ} (b : Band d)

def scale := 2^b.1.val
def offset : ℤ := if b.2.1 then -(if b.2.2 then 3 else 2) else if b.2.2 then 3 else 2
def index (x : ℕ) := box x b.1.val

theorem scale_pos : 0 < b.scale := by unfold scale; positivity

theorem offset_set : b.offset = -3 ∨ b.offset = -2 ∨ b.offset = 2 ∨ b.offset = 3 := by
  unfold offset
  split <;> split <;> omega

def Link (x y : ℕ) :=
  (b.index x:ℤ) - b.index y = b.offset ∧ ¬ Far x y (b.1.val+1)

instance (x y : ℕ) : Decidable (b.Link x y) := by unfold Link; infer_instance

theorem link_far (h : b.Link x y) : Far x y b.1.val := by
  have e := h.1
  have t := b.offset_set
  unfold index at e
  unfold Far
  omega

theorem link_depth (h : b.Link x y) (hx : x < 2^d) (hy : y < 2^d) : b.1.val+2 ≤ d := by
  by_contra! e
  have t : b.1.val+1 = d := by omega
  have u := box_top hx
  have v := box_top hy
  rw [← t,box_next] at u v
  have hf := b.link_far h
  unfold Far at hf
  omega

theorem link_unique {b c : Band d} (h : b.Link x y) (g : c.Link x y) : b = c := by
  have e : b.1 = c.1 := Fin.ext (last_far_unique (b.link_far h) h.2 (c.link_far g) g.2)
  rcases b with ⟨i,p,q⟩
  rcases c with ⟨j,r,s⟩
  change i = j at e
  subst j
  have u := h.1
  have v := g.1
  cases p <;> cases q <;> cases r <;> cases s <;>
    simp only [index,offset,if_true,Bool.false_eq_true,if_false] at u v ⊢ <;> first | rfl | omega

def bandOf (d x y : ℕ) : Option (Band d) :=
  let l := coarsest d x y
  if h : l < d then
    let X := box x l
    let Y := box y l
    some (⟨l,h⟩,decide (X < Y),decide (Y+3 = X ∨ X+3 = Y))
  else none

theorem find_link (hx : x < 2^d) (hy : y < 2^d) (h : Far x y 0) :
    ∃ b : Band d, bandOf d x y = some b ∧ b.Link x y := by
  obtain ⟨hl,hf,hp⟩ := coarsest_spec hx hy h
  unfold bandOf
  dsimp only
  rw [dif_pos hl]
  refine ⟨_,rfl,?_,hp⟩
  unfold Far at hf hp
  rw [box_next,box_next] at hp
  simp only [index,offset,decide_eq_true_eq]
  split <;> split <;> omega

theorem right_unique {z : ℕ} (h : b.Link x y) (g : b.Link x z) : b.index y = b.index z := by
  have := h.1
  have := g.1
  omega

theorem left_unique {z : ℕ} (h : b.Link x y) (g : b.Link z y) : b.index x = b.index z := by
  have := h.1
  have := g.1
  omega

theorem rectangle {u v : ℕ} (h : b.Link x y) (g : b.Link u y) (k : b.Link x v) :
    b.Link u v := by
  have ex := b.left_unique h g
  have ey := b.right_unique h k
  refine ⟨by rw [← ex,← ey]; exact h.1,?_⟩
  have hp := h.2
  unfold index at ex ey
  unfold Far at hp ⊢
  rw [box_next,box_next] at hp ⊢
  rwa [← ex,← ey]

/-- The gap is the signed box displacement plus the two remainders. -/
theorem gap (h : b.Link x y) :
    (x:ℤ)-y = b.offset*b.scale + (x%b.scale:ℕ) - (y%b.scale:ℕ) := by
  have eu : (x:ℤ) = b.index x * (b.scale:ℤ) + (x%b.scale:ℕ) := by
    exact_mod_cast (Nat.div_add_mod x b.scale).symm.trans (by rw [Nat.mul_comm]; rfl)
  have ev : (y:ℤ) = b.index y * (b.scale:ℤ) + (y%b.scale:ℕ) := by
    exact_mod_cast (Nat.div_add_mod y b.scale).symm.trans (by rw [Nat.mul_comm]; rfl)
  rw [← h.1]
  linarith

theorem gap_bounds (h : b.Link x y) :
    (|b.offset|-1)*b.scale ≤ |(x:ℤ)-y| ∧ |(x:ℤ)-y| ≤ (|b.offset|+1)*b.scale := by
  have hx : ((x%b.scale:ℕ):ℤ) < b.scale := by exact_mod_cast Nat.mod_lt x b.scale_pos
  have hy : ((y%b.scale:ℕ):ℤ) < b.scale := by exact_mod_cast Nat.mod_lt y b.scale_pos
  rw [b.gap h]
  rcases b.offset_set with e|e|e|e <;> rw [e] <;> norm_num
  all_goals
    first
    | rw [abs_of_nonpos (by omega)]
    | rw [abs_of_nonneg (by omega)]
    constructor <;> omega

theorem orientation (h : b.Link x y) : (x < y ↔ b.2.1 = true) := by
  have e := h.1
  unfold index box offset at e
  split at e <;> split at e <;> rename_i s t
  all_goals
    constructor
    · intro h'
      have := Nat.div_le_div_right (c := 2^b.1.val) h'.le
      omega
    · intro h'
      first
      | contradiction
      | by_contra! z
        have := Nat.div_le_div_right (c := 2^b.1.val) z
        omega

end Band
end Fourier.Fmm
