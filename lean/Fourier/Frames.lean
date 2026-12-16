import Fourier.Layout
import Fourier.Contraction

/-!
# The four kinds of recursive call

A forest lists occurrences. Inverse calls, repetitions, and masked slots at a
positive public width all pay separately. Ambient caps can be charged uniformly
at twice the root width, so the counting potential need only depend on width.
-/

noncomputable section
namespace Fourier

set_option exponentiation.threshold 8192

inductive Kind | grid | panel | gather | action

structure Frame where
  kind : Kind
  width : ℕ

open Kind Layout

def q (b : ℕ) : ℝ := (b : ℝ) ^ (6 / 5 : ℝ)
def z (b : ℕ) : ℝ := (b : ℝ) ^ (2 / 5 : ℝ)

def coeff : Kind → ℝ
  | grid | action => 1
  | gather => 1 / 256
  | panel => 1 / 65536

def rank : Kind → ℝ
  | panel | grid => 30
  | gather => 31
  | action => 32

def Frame.mass (f : Frame) := coeff f.kind * q f.width
def Frame.reserve (f : Frame) := rank f.kind * z f.width
def total (fs : List Frame) := (fs.map Frame.mass).sum

def Batch (fs : List Frame) (width count : ℕ) : Prop :=
  fs.length ≤ count ∧ ∀ f ∈ fs, f.width ≤ width

/-- Direct circuits are leaves. Split counts combine both child types.
Bisections permit every split within the three-quarter bound. The rules
first group siblings for counting. `perm` admits their actual order of
execution and preserves every occurrence, including repeated calls. -/
inductive Children : Frame → List Frame → Prop where
  | leaf (f) : Children f []
  | split {k b chunks slabs}
      (big : 2 ^ 4096 < b) (kind : k = grid ∨ k = panel)
      (one : Batch chunks (w b) (2 * 256 * M))
      (two : Batch slabs (u b) (2 * 256 * M^2 * t b ^ 5 * J (t b))) :
      Children ⟨k, b⟩ (chunks ++ slabs)
  | permutation {b x y} (sum : x + y = b) (left : 4*x ≤ 3*b) (right : 4*y ≤ 3*b) :
      Children ⟨action, b⟩ [⟨action, x⟩, ⟨action, y⟩, ⟨gather, b⟩, ⟨gather, b⟩]
  | evenOdd {b x y v} (sum : x + y = b) (left : 4*x ≤ 3*b) (right : 4*y ≤ 3*b)
      (middle : v ≤ b) :
      Children ⟨gather, b⟩ [⟨gather, x⟩, ⟨gather, y⟩, ⟨panel, v⟩]
  | perm {f xs ys} (rule : Children f xs) (order : xs.Perm ys) : Children f ys

/-- Adjoint execution reverses sibling order without changing widths. -/
theorem Children.reverse {f fs} (h : Children f fs) : Children f fs.reverse :=
  h.perm (List.reverse_perm fs).symm

theorem q_nonneg (b : ℕ) : 0 ≤ q b := Real.rpow_nonneg (by positivity) _
theorem z_nonneg (b : ℕ) : 0 ≤ z b := Real.rpow_nonneg (by positivity) _

theorem q_mono {a b : ℕ} (h : a ≤ b) : q a ≤ q b :=
  Real.rpow_le_rpow (by positivity) (Nat.cast_le.mpr h) (by norm_num)

theorem z_mono {a b : ℕ} (h : a ≤ b) : z a ≤ z b :=
  Real.rpow_le_rpow (by positivity) (Nat.cast_le.mpr h) (by norm_num)

theorem mass_lower (f : Frame) (hf : 0 < f.width) : 1 / 65536 ≤ f.mass := by
  have h : 1 ≤ q f.width := by simpa [q] using q_mono (a := 1) hf
  rcases f with ⟨k, b⟩
  change 1 ≤ q b at h
  cases k <;> simp only [Frame.mass, coeff] <;> linarith

private theorem batch_bound {fs b c} (h : Batch fs b c) :
    total fs ≤ (c : ℝ) * q b := by
  have aux (xs : List Frame) (hs : ∀ f ∈ xs, f.width ≤ b) :
      total xs ≤ (xs.length : ℝ) * q b := by
    induction xs with
    | nil => simp [total]
    | cons f xs ih =>
      have eq := q_mono (hs f (by simp))
      have hf : f.mass ≤ q b := by
        have hc : coeff f.kind ≤ 1 := by cases f.kind <;> norm_num [coeff]
        exact (mul_le_of_le_one_left (q_nonneg _) hc).trans eq
      have ht := ih (fun a ha => hs a (by simp [ha]))
      change f.mass + total xs ≤ _
      rw [List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul, add_comm]
      exact add_le_add ht hf
  exact (aux fs h.2).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h.1) (q_nonneg _))

private theorem three_quarters {x b : ℕ} (h : 4*x ≤ 3*b) :
    (x : ℝ) ≤ 3*(b : ℝ)/4 := by
  have h' : (4:ℝ)*x ≤ 3*(b:ℝ) := by exact_mod_cast h
  linarith

private theorem halves {b x y : ℕ} (hs : x+y = b) (hl : 4*x ≤ 3*b) (hr : 4*y ≤ 3*b) :
    q x + q y + 2 / 256 * q b ≤ 31 / 32 * q b :=
  bisect_contraction (by positivity) (by positivity) (by exact_mod_cast hs)
    (three_quarters hl) (three_quarters hr)

private theorem split_bound {b : ℕ} (s : Schedule b) :
    4 * 256 * 256^2 * ((M : ℝ) * q (w b) +
      (M : ℝ)^2 * (t b : ℝ)^5 * (J (t b) : ℝ) * q (u b)) ≤ 31/32 * q b := by
  have jm : (J (t b) : ℝ) = 2^820 * (t b : ℝ)^25 := by simp only [J, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
  have mm : (M : ℝ) = 2^160 := by simp only [M, Nat.cast_pow, Nat.cast_ofNat]
  have h1 : (w b : ℝ) * M ≤ b := by exact_mod_cast s.chunk
  have h2 : (u b : ℝ) * M * J (t b) ≤ 2 * (b : ℝ) := by exact_mod_cast s.slab
  rw [mm] at h1 h2 ⊢
  have ht : 1 ≤ (t b : ℝ) := by
    exact_mod_cast show 1 ≤ t b from le_trans (by decide : 1 ≤ 4099) s.t_min
  exact split_contraction (Nat.cast_nonneg b) (Nat.cast_nonneg (w b)) ht
    (Nat.cast_nonneg (u b)) jm h1 h2

/-- The exact transfer counts from the layout imply the padded split limits. -/
theorem scheduled_split {k b chunks slabs} (big : 2 ^ 4096 < b)
    (kind : k = grid ∨ k = panel) (one : Batch chunks (w b) (2 * chunkCalls b))
    (two : Batch slabs (u b) (2 * slabCalls b)) :
    Children ⟨k, b⟩ (chunks ++ slabs) := by
  have s := schedule big
  apply Children.split big kind
  · exact ⟨one.1.trans ((Nat.mul_le_mul_left 2 s.chunk_calls).trans (by
      rw [← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ (by decide))), one.2⟩
  · refine ⟨two.1.trans ((Nat.mul_le_mul_left 2 s.slab_calls).trans ?_), two.2⟩
    simp only [← Nat.mul_assoc]
    repeat' apply Nat.mul_le_mul_right
    decide

private theorem combined (a d x y r : ℝ)
    (h : 4 * 256 * 256^2 * (a*x + d*y) ≤ 31/32*r) (hr : 0 ≤ r) :
    2*256*a*x + 2*256*d*y ≤ 31/32*(1/65536*r) := by linarith

theorem Children.contract {f fs} (hc : Children f fs) :
    total fs ≤ 31 / 32 * f.mass := by
  induction hc with
  | perm _ order ih => exact (order.map Frame.mass).sum_eq.ge.trans ih
  | leaf f =>
    simp only [total, List.map_nil, List.sum_nil, Frame.mass]
    have : 0 ≤ coeff f.kind := by cases f.kind <;> norm_num [coeff]
    exact mul_nonneg (by norm_num) (mul_nonneg this (q_nonneg _))
  | @split k b chunks slabs hb _ h₁ h₂ =>
    have h := add_le_add (batch_bound h₁) (batch_bound h₂)
    rw [show total (chunks ++ slabs) = total chunks + total slabs by
      simp [total, List.sum_append]]
    apply h.trans
    have hsub : 1 / 65536 * q b ≤ (Frame.mk k b).mass :=
      mul_le_mul_of_nonneg_right (show 1 / 65536 ≤ coeff k by
        cases k <;> norm_num [coeff]) (q_nonneg _)
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hsub (by norm_num))
    have bound := combined _ _ _ _ _ (split_bound (schedule hb)) (q_nonneg b)
    simp only [Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, mul_assoc] at bound ⊢
    exact bound
  | @permutation b x y hs hl hr =>
    simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Frame.mass, coeff]
    linarith only [halves hs hl hr]
  | @evenOdd b x y v hs hl hr hm =>
    simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Frame.mass, coeff]
    linarith only [halves hs hl hr, q_mono hm, q_nonneg b]

private theorem short_child {f c : Frame} (hw : 4*c.width ≤ 3*f.width) :
    c.reserve + z f.width ≤ f.reserve := by
  have dec : z c.width ≤ 9/10 * z f.width :=
    space_decay (Nat.cast_nonneg _) (three_quarters hw)
  have cap : rank c.kind ≤ 32 := by cases c.kind <;> norm_num [rank]
  have floor : 30 ≤ rank f.kind := by cases f.kind <;> norm_num [rank]
  have up := mul_le_mul_of_nonneg_right cap (z_nonneg c.width)
  have lo := mul_le_mul_of_nonneg_right floor (z_nonneg f.width)
  unfold Frame.reserve
  linarith only [up, lo, dec, z_nonneg f.width]

/-- A parent's reservation pays its own suspended storage plus any *one*
child reservation. The ranks 32,31,30 cover same-width calls as well. -/
theorem Children.stack {f fs} (h : Children f fs) (c : Frame) (hc : c ∈ fs) :
    c.reserve + z f.width ≤ f.reserve := by
  induction h with
  | perm _ order ih => exact ih (order.mem_iff.mpr hc)
  | leaf => simp at hc
  | @split k b chunks slabs hb _ h₁ h₂ =>
    have s := schedule hb
    have hw : c.width ≤ w b := by
      rcases List.mem_append.mp hc with h | h
      · exact h₁.2 c h
      · exact (h₂.2 c h).trans s.small
    apply short_child
    change 4 * c.width ≤ 3*b
    have := s.half
    omega
  | @permutation b x y _ hl hr =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl
    · exact short_child hl
    · exact short_child hr
    all_goals simp only [Frame.reserve, rank]; linarith
  | @evenOdd b x y v _ hl hr hm =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl
    · exact short_child hl
    · exact short_child hr
    · simp only [Frame.reserve, rank]
      linarith only [z_mono hm]

end Fourier
