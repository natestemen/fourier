import Fourier.SingletonChains

/-!
# Phase-free singleton assignments

A unit row admits only its old slot or one new hit. The insertion
order and the pending name assignment both have weight one. The
resulting permutation is determined by the actual deletion masks.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid

open Edge Geometry DiagramWindow Contents Strip Young Young.SignedInduction
open InputStrip (Placement)
open Young.SignedInduction.Stream (OldIncreasing)

variable {m n k h i j : ℕ} {s : Orientation}

private theorem slot (d : Orientation) (fit : h ≤ 1) (hit : h = k ∨ h = k+1) :
    ∃ p : Placement k h, (∀ t, t = p) ∧ p.weight d = 1 := by
  rcases hit with rfl | rfl
  · exact ⟨.plain,fun t => by cases t; rfl,rfl⟩
  · have hk : k = 0 := by omega
    subst k
    exact ⟨.star 0,fun t => by cases t; congr 1; apply Fin.ext; omega,
      by simp [Placement.weight]⟩

variable (x : (grid s).ColumnStart n n j) (hj : j < n)

include hj in
theorem active_le (hi : i < n) : x.active i ≤ 1 := by
  have h := (x.oldLink hi).2
  change (x.old (i+1)).card + pending Prod.fst i x.bits = (x.old i).card + 1 at h
  have e := x.oldLen hi
  rw [x.active_eq hi]
  obtain ⟨y,eq⟩ := column_continuation x (signs s n) (by omega)
  rw [width_pending x y eq hi] at h
  omega

def Preserves (i : ℕ) (p : GroupN (x.count i)) : Prop :=
  ∀ u < i, ∀ t : Fin (x.count i),
    (x.old u).card ≤ t.val → t.val < (x.old (u+1)).card →
    x.count u ≤ (p t).val ∧ (p t).val < x.count (u+1)

theorem history_perm (hi : i ≤ n) :
    ∃ p : GroupN (x.count i), (∀ F, x.history hj i hi F = F p) ∧
      OldIncreasing (x.old i).card p ∧ Preserves x i p := by
  induction i with
  | zero => exact ⟨1,fun _ => rfl,fun _ _ h _ => h,fun _ e => (Nat.not_lt_zero _ e).elim⟩
  | succ i ih =>
    obtain ⟨p,ev,inc,hp⟩ := ih (by omega)
    obtain ⟨t,only,unit⟩ := slot ((grid s).sign (row i)) (active_le x hj hi) (x.hit hi)
    let start := x.fit hj (Nat.le_of_lt hi)
    let len := x.oldLen hi
    let u := Placement.run start len p t
    refine ⟨u,?_,Placement.run_old_increasing start len p t inc,?_⟩
    · intro F
      rw [ColumnStart.history,Law.push,Fintype.sum_eq_single t]
      · rw [unit,Complex.ofReal_one,one_mul,ev]
      · intro t' ne
        exact (ne (only t')).elim
    · intro a ha b lo up
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ ha) with he | lt
      · subst a
        let v : Fin (x.oldLength i) := ⟨b.val - (x.old i).card,by have := x.oldLen hi; omega⟩
        have pos : b.val = (x.old i).card + v.val := (Nat.add_sub_of_le lo).symm
        change x.count i ≤ (u b).val ∧ (u b).val < x.count (i+1)
        rw [show u b = Fin.natAdd (x.count i) (t.slot v) from
          Placement.old_image start len p t v b pos,Fin.val_natAdd,ColumnStart.count]
        exact ⟨Nat.le_add_right _ _,Nat.add_lt_add_left (t.slot v).isLt _⟩
      · have mono : Monotone (fun a => (x.old (min a n)).card) := by
          apply monotone_nat_of_le_succ
          intro v
          by_cases hv : v < n
          · rw [min_eq_left hv.le,min_eq_left (show v+1 ≤ n from hv)]
            exact size_le (x.oldLink hv).1.le
          · rw [min_eq_right (by omega),min_eq_right (by omega)]
        have le := mono (show a+1 ≤ i from lt)
        dsimp only at le
        rw [min_eq_left (by omega),min_eq_left (by omega)] at le
        have old : b.val < (x.old i).card := up.trans_le le
        let v : Fin (x.count i) := ⟨b.val,old.trans_le start⟩
        have eq : u b = (p v).castAdd (x.active i) :=
          (Placement.flow start len t).perm_prefix p v (by simpa [Placement.flow,v] using old) _ _
        change x.count a ≤ (u b).val ∧ (u b).val < x.count (a+1)
        rw [eq,Fin.val_castAdd]
        exact hp a lt v lo up


theorem single_assignment (d : Orientation) (a b : Young.Cut.Mask m 1) :
    Young.Cut.assignment d a b = if a = b then 1 else 0 := by
  have he : Young.Cut.rename ((Young.Cut.tailBand m 1).embed 1) a = a := by
    apply Young.Cut.base_injective
    rw [Young.Cut.base_rename (Young.Cut.tail_fixed _),map_one,mul_one]
  rw [Young.Cut.assignment,Fintype.sum_eq_single 1,he]
  · cases d <;> simp [Orientation.character]
  · intro p ne
    exact (ne (Subsingleton.elim _ _)).elim

theorem assignment_one :
    ∃ b, x.assignment (signs s n) hj b = 1 := by
  obtain ⟨p,hp,_,_⟩ := history_perm x hj le_rfl
  let m := Young.Cut.readMask (x.length_eq (signs s n) hj) p
  refine ⟨m,?_⟩
  rw [ColumnStart.assignment,Law.mask,hp]
  change (Young.Cut.assignment s m m : ℂ) = 1
  erw [single_assignment s m m,if_pos rfl,Complex.ofReal_one]

private theorem rebase_one {M : ℕ} (e : m = M) {f : Young.Cut.Mask m k → ℂ}
    (h : ∃ a, f a = 1) : ∃ b, rebase e f b = 1 := by
  subst M
  exact h

theorem first_one (X : (grid s).Seam n n j) :
    ∃ b, firstMask (signs s n) hj X b = 1 :=
  rebase_one _ (assignment_one ((grid s).openSeam n hj X) hj)

theorem future_one {j : ℕ} (le : j ≤ n) (X : (grid s).Seam n n j) :
    ∃ p, future (signs s n) le X p = 1 := by
  rcases le.eq_or_lt with h | lt
  · subst j
    exact ⟨Young.Cut.readMask rfl 1,future_end _ _ _⟩
  · obtain ⟨a,ha⟩ := future_one (j := j+1) lt (following (signs s n) lt X)
    obtain ⟨b,hb⟩ := first_one lt X
    exact ⟨(grid s).joinMask lt (a,b),by rw [future_first,ha,hb,one_mul]⟩
termination_by n-j
decreasing_by omega

def W (T : Inputs s n) : GroupN n → ℂ :=
  fun p => tableWave (signs s n) rfl rfl T (groupEquiv s n p)

theorem orth : Wave.Orthonormal (W (s := s) (n := n)) := by
  intro T U
  exact (Equiv.sum_comp (groupEquiv s n) (fun p =>
    conj (tableWave (signs s n) rfl rfl T p) * tableWave (signs s n) rfl rfl U p)).trans
    (tableWave_orthogonal (signs s n) rfl rfl T U)

def deleted (s : Orientation) (n : ℕ) : GroupN n ≃ (grid s).Pending n 0 :=
  (groupEquiv s n).trans (Young.Cut.deletions (rank_empty (g := grid s) rfl)
    ((grid s).rank_rest (Nat.zero_le n)))

theorem W_eq (T : Inputs s n) (p : GroupN n) :
    W T p = future (signs s n) (Nat.zero_le n) (tableStart rfl rfl n n T) (deleted s n p) := rfl

theorem input_one (T : Inputs s n) : ∃ p, W T p = 1 := by
  obtain ⟨b,hb⟩ := future_one (Nat.zero_le n) (tableStart rfl rfl n n T)
  obtain ⟨p,rfl⟩ := (deleted s n).surjective b
  exact ⟨p,hb⟩

def selected (T : Inputs s n) : GroupN n := Classical.choose (input_one T)

theorem selected_one (T : Inputs s n) : W T (selected T) = 1 :=
  Classical.choose_spec (input_one T)

theorem input_delta (T : Inputs s n) : W T = Pi.single (selected T) 1 :=
  unit_hit _ _ ((orth T T).trans (if_pos rfl)) (selected_one T)

theorem selected_injective : Function.Injective (selected (s := s) (n := n)) := by
  intro T U h
  have e : W T = W U := by rw [input_delta,input_delta,h]
  by_contra ne
  have h₁ := orth T U
  rw [e,orth U U,if_pos rfl,if_neg ne] at h₁
  exact one_ne_zero h₁

private theorem cardinal {I J : Type} [Fintype I] [Fintype J]
    (e : (I → ℂ) ≃ₗ[ℂ] (J → ℂ)) : Fintype.card I = Fintype.card J := by
  simpa only [Module.finrank_fintype_fun_eq_card] using e.finrank_eq

theorem selected_bijective : Function.Bijective (selected (s := s) (n := n)) := by
  refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨selected_injective,?_⟩
  exact (cardinal (closedRectangle (signs s n) rfl rfl)).trans
    ((Fintype.card_congr (outputs s n)).symm.trans (cardinal (Young.fourier n)).symm)

def inputs (s : Orientation) (n : ℕ) : GroupN n ≃ Inputs s n :=
  (Equiv.ofBijective selected selected_bijective).symm


theorem input_on (p : GroupN n) :
    tableWave (signs s n) rfl rfl (inputs s n p) = Pi.single (groupEquiv s n p) 1 := by
  funext a
  obtain ⟨q,rfl⟩ := (groupEquiv s n).surjective a
  have h : selected (inputs s n p) = p := (inputs s n).symm_apply_apply p
  change W (inputs s n p) q = _
  rw [input_delta,h]
  simp [Pi.single_apply]

def matrix (s : Orientation) (n : ℕ) := closedRectangle (signs s n) rfl rfl

theorem input_synthesis (v : GroupN n → ℂ) :
    Wave.synth (tableWave (signs s n) rfl rfl) (v ∘ (inputs s n).symm) =
      v ∘ (groupEquiv s n).symm := by
  funext p
  obtain ⟨q,rfl⟩ := (groupEquiv s n).surjective p
  change (∑ T : Inputs s n, (v ∘ (inputs s n).symm) T *
      tableWave (signs s n) rfl rfl T (groupEquiv s n q)) = _
  rw [← Equiv.sum_comp (inputs s n)]
  simp [input_on,Pi.single_apply]

theorem output_analysis (f : Label ((grid s).rank n) → ℂ) (l : Label n) :
    Wave.read chainWave f (outputs s n l) = f (labelEquiv s n l) := by
  change (∑ y, conj (chainWave (chainsOf s l) y) * f y) = _
  rw [chain_delta,Fintype.sum_eq_single (labelEquiv s n l)]
  · simp
  · intro u hu
    simp [hu]

private theorem fourier_cast (e : n = m) (v : GroupN n → ℂ) (l : Label n) :
    Young.fourier m (v ∘ (Equiv.cast (congrArg GroupN e)).symm)
      (Equiv.cast (congrArg Label e) l) = Young.fourier n v l := by
  subst m
  rfl

/-- All group and tableau coordinates occur, and no normalization or
residual sign is needed for either choice of opposite orientations. -/
theorem fourier_eq (s : Orientation) (v : GroupN n → ℂ) (l : Label n) :
    matrix s n (v ∘ (inputs s n).symm) (outputs s n l) = Young.fourier n v l := by
  rw [matrix,← closed_extraction,input_synthesis,output_analysis]
  exact fourier_cast (rank_eq s n).symm v l

end Fourier.RectangleSchedule.UnitGrid
