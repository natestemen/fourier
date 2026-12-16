import Fourier.WindowUnitary

/-!
# Chronological tests on the actual shifted lists

For each step, earlier output rows are raised and future ordinary columns
are lowered. The current labels and every spectator keep their original
contents. The two global tests are equivalent to the absence of any other
opposite label at the two current coordinates. At a simultaneous detour
the common coordinate is allowed. Legal orders also keep every *same-side*
label away from each current coordinate.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Classical

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} {d : Data α β}
  (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k))

def stepOutput (i : Fin k) (b : β) : ℝ :=
  if ∃ a, a < i ∧ reorder Q.val τ a = b then d.q b + 1 else d.q b

def stepInput (i : Fin k) (a : α) : Option ℝ :=
  if ∃ b, i < b ∧ reorder P.val σ b = a then (d.p a).map (· - 1) else d.p a

def stepTable (i : Fin k) : Data α β :=
  ⟨stepOutput Q τ i, stepInput P σ i, fun _ => 1, fun _ => 1⟩

/-- Neither current coordinate collides with another opposite label.
The exceptions are by label, so a shared current coordinate is allowed. -/
def StepClear (i : Fin k) : Prop :=
  (∀ a, a ≠ reorder P.val σ i →
    stepInput P σ i a ≠ some (d.rows Q (τ i))) ∧
  (∀ b, b ≠ reorder Q.val τ i →
    d.cols P (σ i) ≠ some (stepOutput Q τ i b))

omit [LinearOrder α] in
theorem stepOutput_at (i j : Fin k) :
    stepOutput Q τ i (reorder Q.val τ j) =
      if j < i then d.rows Q (τ j) + 1 else d.rows Q (τ j) := by
  simp [stepOutput, (reorder_injective Q.val τ).eq_iff]
  rfl

omit [LinearOrder β] in
theorem stepInput_at (i j : Fin k) :
    stepInput P σ i (reorder P.val σ j) =
      if i < j then (d.cols P (σ j)).map (· - 1) else d.cols P (σ j) := by
  simp [stepInput, (reorder_injective P.val σ).eq_iff]
  rfl

private theorem in_reorder {ι : Type} [LinearOrder ι] (B : Basis ι k) (ρ : Perm (Fin k))
    {x : ι} (hx : x ∈ B.val) : ∃ j, reorder B ρ j = x := by
  rw [← reorder_image B ρ] at hx
  obtain ⟨j, -, hj⟩ := Finset.mem_image.mp hx
  exact ⟨j, hj⟩

omit [LinearOrder α] in
theorem stepOutput_off (i : Fin k) (b : β) (hb : b ∉ Q.val.val) :
    stepOutput Q τ i b = d.q b := by
  refine if_neg ?_
  rintro ⟨j, -, rfl⟩
  exact hb (Q.val.val.orderEmbOfFin_mem Q.val.property (τ j))

omit [LinearOrder β] in
theorem stepInput_off (i : Fin k) (a : α) (ha : a ∉ P.val.val) :
    stepInput P σ i a = d.p a := by
  refine if_neg ?_
  rintro ⟨j, -, rfl⟩
  exact ha (P.val.val.orderEmbOfFin_mem P.val.property (σ j))

private theorem shifted_eq_iff (x : ℝ) (y : Option ℝ) :
    y.map (· - 1) = some x ↔ y = some (x + 1) := by
  cases y with
  | none => simp
  | some y => simp [sub_eq_iff_eq_add]

/-- No spectator can invalidate either test, since both ends of every
forced pair belong to the chosen subsets. -/
theorem stepClear_iff (i : Fin k) :
    StepClear Q τ P σ i ↔
      (∀ j, j ≠ i → stepInput P σ i (reorder P.val σ j) ≠ some (d.rows Q (τ i))) ∧
      (∀ j, j ≠ i → d.cols P (σ i) ≠ some (stepOutput Q τ i (reorder Q.val τ j))) := by
  constructor
  · exact fun h => ⟨fun j hj => h.1 _ ((reorder_injective P.val σ).ne hj),
      fun j hj => h.2 _ ((reorder_injective Q.val τ).ne hj)⟩
  rintro ⟨hc, hr⟩
  constructor
  · intro a ha eq
    have hm : a ∈ P.val.val := by
      by_contra hn
      rw [stepInput_off P σ i a hn] at eq
      exact hn (P.property a ⟨reorder Q.val τ i, eq⟩)
    obtain ⟨j, rfl⟩ := in_reorder P.val σ hm
    exact hc j (fun he => ha (congrArg _ he)) eq
  · intro b hb eq
    have hm : b ∈ Q.val.val := by
      by_contra hn
      rw [stepOutput_off Q τ i b hn] at eq
      exact hn (Q.property b ⟨reorder P.val σ i, eq⟩)
    obtain ⟨j, rfl⟩ := in_reorder Q.val τ hm
    exact hr j (fun he => hb (congrArg _ he)) eq

theorem admissible_iff_stepClear :
    Admissible (d.rows Q ∘ τ) (d.cols P) σ ↔ ∀ i, StepClear Q τ P σ i := by
  constructor
  · intro ok i
    rw [stepClear_iff]
    constructor
    · intro j hj
      rw [stepInput_at]
      split
      · rename_i h
        exact fun e => ok.2 i j h ((shifted_eq_iff _ _).mp e)
      · exact ok.1 i j (lt_of_le_of_ne (le_of_not_gt (by assumption)) hj)
    · intro j hj
      rw [stepOutput_at]
      split
      · exact ok.2 j i (by assumption)
      · exact ok.1 j i (lt_of_le_of_ne (le_of_not_gt (by assumption)) hj.symm)
  · intro h
    constructor
    · intro a b hba
      have hw := ((stepClear_iff Q τ P σ a).mp (h a)).1 b hba.ne
      rwa [stepInput_at, if_neg (not_lt.mpr hba.le)] at hw
    · intro a b hab
      have hw := ((stepClear_iff Q τ P σ b).mp (h b)).2 a hab.ne
      rwa [stepOutput_at, if_pos hab] at hw

omit [LinearOrder α] in
theorem stepOutput_ne (i : Fin k) (b : β) (g : IntegerBoundary d)
    (l : Legal (d.rows Q ∘ τ)) (hb : b ≠ reorder Q.val τ i) :
    stepOutput Q τ i b ≠ d.rows Q (τ i) := by
  unfold stepOutput
  split
  · rename_i h
    obtain ⟨j, hji, rfl⟩ := h
    intro he
    have hgap : (d.rows Q ∘ τ) i - (d.rows Q ∘ τ) j = 1 := by
      change d.rows Q (τ i) - d.q (reorder Q.val τ j) = 1
      rw [← he, add_sub_cancel_left]
    have hlt := l j i hji
    rw [hgap] at hlt
    exact hlt.elim (not_lt.mpr zero_le_one) (lt_irrefl _)
  · exact g.injective.ne hb

omit [LinearOrder β] in
theorem stepInput_ne (i : Fin k) (a : α) (g : IntegerBoundary d)
    (m : OldLegal (d.cols P) σ) (ha : a ≠ reorder P.val σ i) :
    stepInput P σ i a ≠ d.cols P (σ i) := by
  unfold stepInput
  split
  · rename_i h
    obtain ⟨j, hij, rfl⟩ := h
    change (d.cols P (σ j)).map (· - 1) ≠ d.cols P (σ i)
    intro e
    cases hi : d.cols P (σ i) with
    | none =>
      have hj : d.cols P (σ j) = none := by simpa using e.trans hi
      exact hij.ne (σ.injective (g.columns P (hi.trans hj.symm)))
    | some y => exact m i j y hij hi ((shifted_eq_iff _ _).mp (e.trans hi))
  · exact g.inputDistinct.ne ha

/-- If the current labels coincide, legality alone rules out a second
label on either side at that content. -/
theorem matched_clear (i : Fin k) (g : IntegerBoundary d)
    (l : Legal (d.rows Q ∘ τ)) (m : OldLegal (d.cols P) σ)
    (hm : d.cols P (σ i) = some (d.rows Q (τ i))) : StepClear Q τ P σ i := by
  constructor
  · intro a ha
    rw [← hm]
    exact stepInput_ne P σ i a g m ha
  · intro b hb
    rw [hm]
    exact fun e => stepOutput_ne Q τ i b g l hb (Option.some.inj e).symm

variable [Fintype α] [Fintype β] in
theorem stepTable_zero (i : Fin k) (g : IntegerBoundary d)
    (l : Legal (d.rows Q ∘ τ)) (m : OldLegal (d.cols P) σ) (bad : ¬ StepClear Q τ P σ i) :
    (stepTable Q τ P σ i).normalized.particle (reorder Q.val τ i) (reorder P.val σ i) = 0 := by
  have hn : d.cols P (σ i) ≠ some (d.rows Q (τ i)) :=
    fun he => bad (matched_clear Q τ P σ i g l m he)
  have hr : stepOutput Q τ i (reorder Q.val τ i) = d.rows Q (τ i) := by simp [stepOutput_at]
  have hc : stepInput P σ i (reorder P.val σ i) = d.cols P (σ i) := by simp [stepInput_at]
  have hf : (stepTable Q τ P σ i).normalized.forceOut (reorder Q.val τ i) ∨
      (stepTable Q τ P σ i).normalized.forceIn (reorder P.val σ i) := by
    by_contra w
    apply bad
    constructor
    · intro a _ he
      exact w (.inl ⟨a, he.trans (congrArg some hr.symm)⟩)
    · intro b _ he
      exact w (.inr ⟨b, hc.trans he⟩)
  have he : (stepTable Q τ P σ i).normalized.p (reorder P.val σ i) ≠
      some ((stepTable Q τ P σ i).normalized.q (reorder Q.val τ i)) :=
    fun e => hn (hc.symm.trans (e.trans (congrArg some hr)))
  rw [particle, Matrix.of_apply, if_neg he, if_pos hf, Complex.ofReal_zero]

omit [LinearOrder α] [LinearOrder β] in
/-- In a unit-spaced output pair the upper endpoint is tied. The
interlacing input above the lower endpoint cannot fit strictly between
two consecutive integers. -/
theorem Interlaced.upper_forced (u : d.Interlaced) (b c : β) (h : d.q b + 1 = d.q c) :
    d.forceOut c := by
  obtain ⟨a, rfl⟩ := u.upperRow.surjective c
  have hbc : d.q b < d.q (u.upperRow a) := by rw [← h]; exact lt_add_one _
  obtain ⟨j, rfl⟩ := u.upperRow.surjective b
  cases ha : d.p a with
  | none =>
    have ea := u.inputDistinct (ha.trans u.isStar.symm)
    rw [ea] at hbc
    cases hj : d.p j with
    | none =>
      have ej := u.inputDistinct (hj.trans u.isStar.symm)
      rw [ej] at hbc
      exact (lt_irrefl _ hbc).elim
    | some x =>
      exact (hbc.asymm ((u.bottom j x hj).trans_le (u.upper j x hj))).elim
  | some y =>
    have lt : d.q (u.upperRow j) < y := by
      cases hj : d.p j with
      | none =>
        rw [u.inputDistinct (hj.trans u.isStar.symm)]
        exact u.bottom a y ha
      | some x =>
        rcases lt_trichotomy x y with hxy | hxy | hxy
        · exact u.lower j a x y hj ha hxy
        · have he := u.inputDistinct (hj.trans ((congrArg some hxy).trans ha.symm))
          exact (hbc.ne (by rw [he])).elim
        · exact (hbc.asymm ((u.lower a j y x ha hj hxy).trans_le (u.upper j x hj))).elim
    have ge := u.upper a y ha
    obtain ⟨w, hw⟩ := u.input a y ha
    have same : y = d.q (u.upperRow a) := by
      apply le_antisymm ge
      rw [← h, u.output, hw]
      rw [u.output, hw] at lt
      have gap : u.z (u.upperRow j) < w := by exact_mod_cast lt
      exact_mod_cast show u.z (u.upperRow j) + 1 ≤ w by omega
    exact ⟨a, ha.trans (congrArg some same)⟩

omit [LinearOrder α] in
theorem stepOutput_injective (i : Fin k) (u : d.Interlaced) (l : Legal (d.rows Q ∘ τ)) :
    Function.Injective (stepOutput Q τ i) := by
  have no (b c : β) (hb : ∃ j, j < i ∧ reorder Q.val τ j = b)
      (hc : ¬ ∃ j, j < i ∧ reorder Q.val τ j = c) : d.q b + 1 ≠ d.q c := by
    intro e
    obtain ⟨j, hj, rfl⟩ := hb
    obtain ⟨m, rfl⟩ := in_reorder Q.val τ (Q.property c (u.upper_forced _ _ e))
    have him : i ≤ m := le_of_not_gt fun hm => hc ⟨m, hm, rfl⟩
    have hgap : (d.rows Q ∘ τ) m - (d.rows Q ∘ τ) j = 1 := by
      change d.q (reorder Q.val τ m) - d.q (reorder Q.val τ j) = 1
      rw [← e, add_sub_cancel_left]
    have hlt := l j m (hj.trans_le him)
    rw [hgap] at hlt
    exact hlt.elim (not_lt.mpr zero_le_one) (lt_irrefl _)
  intro b c he
  unfold stepOutput at he
  split_ifs at he with hb hc hc
  · exact u.boundary.injective (add_right_cancel he)
  · exact (no b c hb hc he).elim
  · exact (no c b hc hb he.symm).elim
  · exact u.boundary.injective he

omit [LinearOrder β] in
theorem stepInput_injective (i : Fin k) (u : d.Interlaced) (m : OldLegal (d.cols P) σ) :
    Function.Injective (stepInput P σ i) := by
  have no (a b : α) (ha : ∃ j, i < j ∧ reorder P.val σ j = a)
      (hb : ¬ ∃ j, i < j ∧ reorder P.val σ j = b) : (d.p a).map (· - 1) ≠ d.p b := by
    intro e
    cases eb : d.p b with
    | none =>
      have ea : d.p a = none := by simpa using e.trans eb
      exact hb ((u.inputDistinct (ea.trans eb.symm)) ▸ ha)
    | some x =>
      have ea := (shifted_eq_iff _ _).mp (e.trans eb)
      obtain ⟨z, hz⟩ := u.boundary.lower b a x eb ea
      have hf : d.forceIn b := ⟨z, eb.trans (congrArg some hz.symm)⟩
      obtain ⟨j, hj, rfl⟩ := ha
      obtain ⟨l, rfl⟩ := in_reorder P.val σ (P.property b hf)
      have hli : l ≤ i := le_of_not_gt fun h => hb ⟨l, h, rfl⟩
      exact m l j x (hli.trans_lt hj) eb ea
  intro a b he
  unfold stepInput at he
  split_ifs at he with ha hb hb
  · apply u.inputDistinct
    cases ea : d.p a <;> cases eb : d.p b <;> simp_all only [Option.map_none,
      Option.map_some, Option.some.injEq, reduceCtorEq, sub_left_inj]
  · exact (no a b ha hb he).elim
  · exact (no b a hb ha he.symm).elim
  · exact u.inputDistinct he

end Fourier.SignedWindow.Data
