import Fourier.OneBox

/-!
# A singleton crossing inside the cycle transversal

At an old tag, split the cycle into the final adjacent exchange and a
smaller cycle. The two branching paths leave at most one intermediate
tableau in the matrix product. The surviving coefficient depends only
on the four shapes. At the last tag the input is a new match.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents Equiv

variable {n : ℕ}

theorem cycle_stop : cycle (Fin.last n) = 1 := by
  ext j
  cases j using Fin.lastCases with
  | last => rw [cycle_last]; rfl
  | cast a => rw [cycle_cast, Fin.val_last, if_pos (show a.val < n from a.isLt)]; rfl

theorem cycle_continue (i : Fin (n+1)) :
    cycle i.castSucc = fixLast (cycle i) * swap (Fin.last n).castSucc (Fin.last (n+1)) := by
  ext j
  rw [Perm.mul_apply]
  cases j using Fin.lastCases with
  | last => rw [cycle_last, swap_apply_right, fixLast_cast, cycle_last]
  | cast j =>
    rw [cycle_cast]
    cases j using Fin.lastCases with
    | last =>
      rw [swap_apply_left, fixLast_last, Fin.val_castSucc, if_neg (Nat.not_lt.mpr i.le_last)]
      rfl
    | cast j =>
      rw [swap_apply_of_ne_of_ne (mt Fin.castSucc_inj.mp j.castSucc_ne_last)
        j.castSucc.castSucc_ne_last, fixLast_cast, cycle_cast]
      simp only [Fin.val_castSucc]
      split <;> rfl

theorem match_entry {μ : Shape n} {ν : Shape (n+1)} (h : μ.val ≤ ν.val)
    (Q : Tableau ν) (P : Tableau μ) :
    oneBox h Q (Fin.last n) P = if Q = addLast h P then (weight μ ν : ℂ) else 0 := by
  simp [oneBox, cycle_stop, (representation _).one, Matrix.one_apply, mul_ite]
  split <;> simp

variable {τ : Shape n} {μ σ : Shape (n+1)} {ν : Shape (n+2)}
  (k : τ.val ≤ μ.val) (h : μ.val ≤ ν.val) (l : τ.val ≤ σ.val) (g : σ.val ≤ ν.val)

private theorem only_path (P : Tableau τ) (Q : Tableau σ) (i : Fin (n+1)) (U : Tableau ν)
    (hn : (representation (n+2)).rep ν (fixLast (cycle i)) (addLast g Q) U *
      generator ν (Fin.last n).castSucc (Fin.last (n+1)) U (addLast h (addLast k P)) ≠ 0) :
    ∃ e : τ.val ≤ σ.val, U = addLast g (addLast e P) := by
  obtain ⟨⟨κ,R,r⟩,rfl⟩ := (branchEquiv ν).surjective U
  change (representation (n+2)).rep ν (fixLast (cycle i)) (addLast g Q) (addLast r R) *
    generator ν _ _ (addLast r R) (addLast h (addLast k P)) ≠ 0 at hn
  by_cases he : σ = κ
  · subst κ
    have hb (j : Fin n) : R.box j.castSucc = P.box j := by
      have e : (addLast g R).box j.castSucc.castSucc =
          (addLast h (addLast k P)).box j.castSucc.castSucc := by
        by_cases ha : addLast g R = addLast h (addLast k P)
        · rw [ha]
        · have eq := generator_support (i := (Fin.last n).castSucc) (j := Fin.last (n+1))
            rfl _ _ ha (right_ne_zero_of_mul hn) j.castSucc.castSucc
          rw [swap_apply_of_ne_of_ne (mt Fin.castSucc_inj.mp j.castSucc_ne_last)
            j.castSucc.castSucc_ne_last] at eq
          exact eq
      simpa only [addLast_box] using e
    have e : τ.val ≤ σ.val := by
      intro c hc
      obtain ⟨j, rfl⟩ := (P.mem_iff c).mp hc
      exact (R.mem_iff _).mpr ⟨_,hb j⟩
    refine ⟨e, congrArg (addLast g) (Tableau.ext_prefix ?_)⟩
    intro j
    rw [hb, addLast_box]
  · exact (hn (by rw [restriction_other g r he, zero_mul])).elim

theorem no_path (bad : ¬ τ.val ≤ σ.val) (P : Tableau τ) (Q : Tableau σ) (i : Fin (n+1)) :
    oneBox h (addLast g Q) i.castSucc (addLast k P) = 0 := by
  rw [oneBox, cycle_continue, (representation _).mul, representation_swap _ _ _ rfl,
    Matrix.mul_apply, Finset.sum_eq_zero, mul_zero, Complex.ofReal_zero]
  intro U _
  exact by_contra fun hn => bad (only_path k h g P Q i U hn).choose

/-- Dimension-adjusted exchange. Both sides of the crossing have the
same first n entries, encoded here by P. -/
def factor (P : Tableau τ) : ℝ :=
  weight μ ν / weight τ σ *
    generator ν (Fin.last n).castSucc (Fin.last (n+1))
      (addLast g (addLast l P)) (addLast h (addLast k P))

theorem old_entry (P : Tableau τ) (Q : Tableau σ) (i : Fin (n+1)) :
    oneBox h (addLast g Q) i.castSucc (addLast k P) =
      (factor k h l g P : ℂ) * oneBox l Q i P := by
  rw [oneBox, cycle_continue, (representation _).mul, representation_swap _ _ _ rfl,
    Matrix.mul_apply, Fintype.sum_eq_single (addLast g (addLast l P))]
  · rw [restriction_same, oneBox, ← Complex.ofReal_mul, factor]
    have ht := (weight_pos τ σ).ne'
    congr 1
    field_simp
  · intro U hu
    exact by_contra fun hn => hu (only_path k h g P Q i U hn).choose_spec

/-- The content on a branching edge, independent of the path below it. -/
def edge {α : Shape n} {β : Shape (n+1)} (e : α.val ≤ β.val) : ℝ :=
  eigen β (addLast e (Classical.choice (tableau_nonempty α))) (Fin.last n)

theorem edge_eq {α : Shape n} {β : Shape (n+1)} (e : α.val ≤ β.val) (T : Tableau α) :
    eigen β (addLast e T) (Fin.last n) = edge e := by
  unfold edge eigen Tableau.content
  rw [added_cell e T (Classical.choice (tableau_nonempty α))]

private theorem second_last (P : Tableau τ) :
    eigen ν (addLast h (addLast k P)) (Fin.last n).castSucc = edge k := by
  rw [← edge_eq k P]
  simp only [eigen, Tableau.content, addLast_box]

theorem diagonal (P : Tableau τ) :
    factor k h k h P = weight μ ν / weight τ μ * (edge h - edge k)⁻¹ := by
  unfold factor
  have eq := generator_axial (i := (Fin.last n).castSucc) (j := Fin.last (n+1))
    rfl (addLast h (addLast k P))
  rw [edge_eq, second_last] at eq
  rw [eq_inv_of_mul_eq_one_left eq]

theorem off_diagonal (ne : μ ≠ σ) (P : Tableau τ) :
    factor k h l g P = weight μ ν / weight τ σ *
      (if edge k = edge g ∧ edge h = edge l then Word.mix (edge g - edge l) else 0) := by
  have hf : eigen ν (addLast h (addLast k P)) =
      Word.flip (Fin.last n).castSucc (Fin.last (n+1)) (eigen ν (addLast g (addLast l P))) ↔
      edge k = edge g ∧ edge h = edge l := by
    constructor
    · intro e
      exact ⟨by simpa only [Word.flip, swap_apply_left, second_last, edge_eq] using
                congrFun e (Fin.last n).castSucc,
             by simpa only [Word.flip, swap_apply_right, second_last, edge_eq] using
                congrFun e (Fin.last (n+1))⟩
    · intro e
      funext j
      cases j using Fin.lastCases with
      | last => simpa only [Word.flip, swap_apply_right, second_last, edge_eq] using e.2
      | cast j =>
        cases j using Fin.lastCases with
        | last => simpa only [Word.flip, swap_apply_left, second_last, edge_eq] using e.1
        | cast j =>
          rw [Word.flip, swap_apply_of_ne_of_ne (mt Fin.castSucc_inj.mp j.castSucc_ne_last)
            j.castSucc.castSucc_ne_last]
          simp only [eigen, Tableau.content, addLast_box]
  simp only [factor, generator, Matrix.of_apply, if_neg (addLast_ne g h ne.symm _ _),
    zero_add, hf, Word.gap, second_last, edge_eq]

theorem factor_eq (P T : Tableau τ) : factor k h l g P = factor k h l g T := by
  by_cases ne : μ = σ
  · subst σ
    rw [diagonal, diagonal]
  · rw [off_diagonal k h l g ne, off_diagonal k h l g ne]

end Fourier.Young.Grid
