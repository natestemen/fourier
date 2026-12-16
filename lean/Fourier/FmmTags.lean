import Fourier.FmmSchedule

/-!
# Common descriptors for the rectangular Cauchy launches

A near tag is a signed singleton offset and the optional star uses a
tag of its own. The same finite list works for both launch directions.
-/

namespace Fourier.Fmm
open FiniteExterior

def Near (t : Bool) (x y : ℕ) : Prop := if t then y = x+1 else x = y+1
instance (t : Bool) (x y : ℕ) : Decidable (Near t x y) := by unfold Near; infer_instance

namespace Tag
variable {d : ℕ}

def Link : Tag d → ℕ → Option ℕ → Prop
  | none, _, none => True
  | some (.inl t), x, some y => Near t x y
  | some (.inr b), x, some y => b.Link x y
  | _,_,_ => False

instance : (t : Tag d) → (x : ℕ) → (y : Option ℕ) → Decidable (Link t x y)
  | none, _, none => isTrue trivial
  | none, _, some _ => isFalse id
  | some (.inl i), x, some y => inferInstanceAs (Decidable (Near i x y))
  | some (.inr b), x, some y => inferInstanceAs (Decidable (b.Link x y))
  | some (.inl _), _, none => isFalse id
  | some (.inr _), _, none => isFalse id

def tagOf (d x : ℕ) : Option ℕ → Tag d
  | none => none
  | some y =>
    if Far x y 0 then (Band.bandOf d x y).map Sum.inr
    else some (.inl (decide (x < y)))

def Valid (d x : ℕ) : Option ℕ → Prop
  | none => True
  | some y => y < 2^d ∧ x ≠ y

theorem hit {x : ℕ} {y : Option ℕ} (hx : x < 2^d) (hy : Valid d x y) :
    Link (tagOf d x y) x y := by
  cases y with
  | none => trivial
  | some y =>
    obtain ⟨hy,ne⟩ := hy
    rw [tagOf]
    split
    · next e =>
      obtain ⟨b,hb,h⟩ := Band.find_link hx hy e
      rw [hb,Option.map_some,Link]
      exact h
    · next e =>
      simp only [Far,box,pow_zero,Nat.div_one] at e
      rw [Link,Near]
      simp only [decide_eq_true_eq]
      split <;> omega

theorem near_not_far {t : Bool} {x y : ℕ} (h : Near t x y) : ¬Far x y 0 := by
  simp only [Far,box,pow_zero,Nat.div_one]
  unfold Near at h
  split at h <;> omega

theorem unique {x : ℕ} {y : Option ℕ} {t u : Tag d} (h : Link t x y) (g : Link u x y) :
    t = u := by
  rcases t with _|(_|b) <;> rcases u with _|(_|c) <;> cases y <;>
    simp only [Link] at h g <;> try contradiction
  · rfl
  · rename_i i j y
    cases i <;> cases j <;> simp [Near] at h g ⊢ <;> omega
  · exact (near_not_far h (far_down (c.link_far g) (Nat.zero_le _))).elim
  · exact (near_not_far g (far_down (b.link_far h) (Nat.zero_le _))).elim
  · rw [Band.link_unique h g]

theorem rectangle {t : Tag d} {x u : ℕ} {y v : Option ℕ}
    (h : Link t x y) (g : Link t u y) (k : Link t x v) : Link t u v := by
  rcases t with _|(i|b) <;> cases y <;> cases v <;>
    simp only [Link] at h g k ⊢ <;> try contradiction
  · cases i <;> simp [Near] at h g k ⊢ <;> omega
  · exact b.rectangle h g k

/-- Zero-based public descriptor index. The last far level has no
matches on d-bit coordinates and supplies harmless extra padding. -/
def number : Tag d → ℕ
  | none => 0
  | some (.inl i) => 1+i.toNat
  | some (.inr (l,p,q)) => 3+4*l.val+2*p.toNat+q.toNat

theorem number_bound (t : Tag d) : number t < 4*d+3 := by
  rcases t with _|(i|⟨l,p,q⟩)
  · simp [number]
  · cases i <;> simp [number]
  · cases p <;> cases q <;> simp [number] <;> omega

theorem number_injective : Function.Injective (number (d := d)) := by
  rintro (_|(_|⟨l,p,q⟩)) (_|(_|⟨l',p',q'⟩)) h
  all_goals simp only [number] at h
  · rfl
  · omega
  · omega
  · omega
  · rename_i i j; cases i <;> cases j <;> simp_all
  · rename_i i; cases i <;> simp at h <;> omega
  · omega
  · rename_i i; cases i <;> simp at h <;> omega
  · cases p <;> cases p' <;> cases q <;> cases q' <;> simp at h ⊢ <;> omega

def wire (a : Plan) (t : Tag a.d) : Fin a.J :=
  ⟨number t,(number_bound _).trans_le ((card_tags _).symm.trans_le (slots a))⟩

theorem wire_injective (a : Plan) : Function.Injective (wire a) :=
  fun _ _ e => number_injective (congrArg Fin.val e)

end Tag

noncomputable section

def gap (x : ℕ) : Option ℕ → ℝ
  | none => 1
  | some y => (x:ℝ) - y

namespace Tag
variable {d : ℕ}

def negative : Tag d → Bool
  | none => false
  | some (.inl i) => i
  | some (.inr b) => b.2.1

def sign (t : Tag d) : ℝ := if negative t then -1 else 1

theorem sign_sq (t : Tag d) : sign t ^ 2 = 1 := by unfold sign; split <;> norm_num

theorem signed_gap {t : Tag d} {x : ℕ} {y : Option ℕ} (h : Link t x y) :
    sign t * gap x y = |gap x y| := by
  rcases t with _|(i|b) <;> cases y <;> simp only [Link] at h <;> try contradiction
  · simp [gap,sign,negative]
  · rename_i y
    cases i <;> simp [Near] at h <;> subst_vars <;> simp [gap,sign,negative]
  · rename_i y
    have ho := b.orientation h
    rw [gap,sign,negative]
    split
    · next e =>
      have ne : (x:ℝ) < y := by exact_mod_cast ho.mpr e
      rw [abs_of_neg (by linarith : (x:ℝ)-y < 0)]
      ring
    · next e =>
      have ne : (y:ℝ) ≤ x := by exact_mod_cast not_lt.mp (mt ho.mp e)
      rw [abs_of_nonneg (sub_nonneg.mpr ne),one_mul]

def floorGap : Tag d → ℝ
  | some (.inr b) => ((|b.offset|-1)*b.scale:ℤ)
  | _ => 1

theorem floor_pos (t : Tag d) : 0 < floorGap t := by
  rcases t with _|(i|b)
  · exact one_pos
  · exact one_pos
  · rw [floorGap]
    have e : 0 < |b.offset|-1 := by
      rcases b.offset_set with h|h|h|h <;> rw [h] <;> norm_num
    exact_mod_cast mul_pos e (Int.natCast_pos.mpr b.scale_pos)

theorem gap_range {t : Tag d} {x : ℕ} {y : Option ℕ} (h : Link t x y) :
    floorGap t ≤ |gap x y| ∧ |gap x y| ≤ 3*floorGap t := by
  rcases t with _|(i|b) <;> cases y <;> simp only [Link] at h <;> try contradiction
  · norm_num [floorGap,gap]
  · cases i <;> simp [Near] at h <;> subst_vars <;> norm_num [gap,floorGap]
  · rename_i y
    rw [floorGap,gap]
    obtain ⟨lo,hi⟩ := b.gap_bounds h
    have he : |b.offset|+1 ≤ 3*(|b.offset|-1) := by
      rcases b.offset_set with e|e|e|e <;> rw [e] <;> norm_num
    have h' := hi.trans (mul_le_mul_of_nonneg_right he (by positivity))
    rw [mul_assoc] at h'
    exact ⟨by exact_mod_cast lo,by exact_mod_cast h'⟩

end Tag
end
end Fourier.Fmm
