import Fourier.CellCoordinates
import Fourier.ColumnFront
import Fourier.ColumnDetour

/-!
# Last crossing of a coherent singleton column

The incoming alternatives are a new match or a smaller column with
a specified predecessor. Removing the last cell of the output tableau
determines which incoming words are compatible.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid.Column
open Contents OneBox

variable {n : ℕ} (μ : Shape (n+1))

/-- The only nontrivial numerical matrix used by this crossing. -/
def active : Matrix (Up μ) (Option (Down μ)) ℂ :=
  (nodes μ).table.normalized.particle.submatrix (rowLabels μ) (colLabels μ)

theorem active_eq : active μ = (cell μ).map Complex.ofReal :=
  (window_cell μ).trans (byContent_eq μ)

/-- The previous output path has to be the prefix of the final tableau.
A change of side shape has positive unit weight. -/
def oldTurn (v : Destination μ) (a : Down μ) (b : Destination a.val) : ℂ :=
  if g : b.1.val.val ≤ v.1.val.val then
    if v.2 = addLast g b.2 then
      if μ = b.1.val then active μ v.1 (some a) else 1
    else 0
  else 0

def turn : Matrix (Destination μ) (Mid μ) ℂ :=
  Matrix.of fun v u => match u with
  | .inl P => if v.2 = addLast v.1.property P then active μ v.1 none else 0
  | .inr ⟨a,b⟩ => oldTurn μ v a b

theorem turn_star (v : Destination μ) (P : Tableau μ) :
    turn μ v (.inl P) = matrix μ v (Fin.last (n+1), P) := by
  change (if v.2 = addLast v.1.property P then active μ v.1 none else 0) =
    oneBox v.1.property v.2 (Fin.last (n+1)) P
  rw [match_entry, active_eq]
  rfl

private theorem path_eq {σ σ' : Shape (n+1)} {ν : Shape (n+2)}
    {g : σ.val ≤ ν.val} {g' : σ'.val ≤ ν.val} {Q : Tableau σ} {Q' : Tableau σ'}
    (e : addLast g Q = addLast g' Q') :
    (⟨⟨σ,g⟩,Q⟩ : Σ d : Down ν, Tableau d.val) = ⟨⟨σ',g'⟩,Q'⟩ :=
  (splitTableau ν).injective e

private theorem live {σ : Shape (n+1)} (v : Up μ) (a : Down μ)
    (g : σ.val ≤ v.val.val) (Q : Tableau σ) (b : Destination a.val)
    (h : oldTurn μ ⟨v,addLast g Q⟩ a b ≠ 0) :
    ∃ l : a.val.val ≤ σ.val, b = ⟨⟨σ,l⟩,Q⟩ := by
  obtain ⟨⟨σ',l'⟩,Q'⟩ := b
  simp only [oldTurn] at h
  split at h
  next g' =>
    split at h
    next e =>
      have ep := path_eq e
      have es : σ = σ' := congrArg (fun z => z.1.val) ep
      subst σ'
      have eq : Q = Q' := eq_of_heq (Sigma.ext_iff.mp ep).2
      subst Q'
      exact ⟨l',rfl⟩
    next => exact (h rfl).elim
  next => exact (h rfl).elim

/-- There is at most one intermediate path for each pair of endpoints. -/
theorem old_sum (v : Destination μ) (a : Down μ) (i : Fin (n+1)) (P : Tableau a.val) :
    (∑ b : Destination a.val, oldTurn μ v a b * matrix a.val b (i,P)) =
      matrix μ v (i.castSucc,addLast a.property P) := by
  obtain ⟨v,W⟩ := v
  obtain ⟨⟨⟨σ,g⟩,Q⟩,rfl⟩ := (splitTableau v.val).surjective W
  change (∑ b : Destination a.val, oldTurn μ ⟨v,addLast g Q⟩ a b * matrix a.val b (i,P)) =
    oneBox v.property (addLast g Q) i.castSucc (addLast a.property P)
  by_cases l : a.val.val ≤ σ.val
  · rw [Fintype.sum_eq_single (⟨⟨σ,l⟩,Q⟩ : Destination a.val)]
    · rw [old_entry a.property v.property l g, ← old_eq v.property g a l,
        ← cross_eq v.property g a l]
      simp only [oldTurn, dif_pos g, if_true, active_eq, Matrix.map_apply, cross,
        matrix, Matrix.of_apply]
      split <;> simp
    · intro b ne
      have he : oldTurn μ ⟨v,addLast g Q⟩ a b = 0 := by
        by_contra hn
        exact ne (live μ v a g Q b hn).choose_spec
      rw [he, zero_mul]
  · rw [no_path a.property v.property g l]
    apply Finset.sum_eq_zero
    intro b _
    have he : oldTurn μ ⟨v,addLast g Q⟩ a b = 0 := by
      by_contra hn
      exact l (live μ v a g Q b hn).choose
    rw [he, zero_mul]

/-- One whole induction block factors through the tagged middle space. -/
theorem factorization : turn μ * front μ = matrix μ := by
  ext v ⟨i,P⟩
  rw [Matrix.mul_apply]
  cases i using Fin.lastCases with
  | last =>
    simp only [front_last, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, if_true, turn_star]
  | cast i =>
    obtain ⟨⟨a,P⟩,rfl⟩ := (splitTableau μ).surjective P
    change (∑ u, turn μ v u * front μ u (i.castSucc,addLast a.property P)) = _
    simp only [front_old, Finset.mul_sum, mul_ite, mul_zero]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, if_true]
    exact old_sum μ v a i P

theorem turn_eq : turn μ = matrix μ * (front μ)ᴴ := by
  rw [← factorization, Matrix.mul_assoc, front_rows, Matrix.mul_one]

theorem turn_columns : (turn μ)ᴴ * turn μ = 1 := by
  rw [turn_eq, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    Matrix.mul_assoc, ← Matrix.mul_assoc (matrix μ)ᴴ, OneBox.columns, Matrix.one_mul,
    front_rows]

theorem turn_rows : turn μ * (turn μ)ᴴ = 1 := by
  rw [turn_eq, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    Matrix.mul_assoc, ← Matrix.mul_assoc (front μ)ᴴ, front_columns, Matrix.one_mul,
    OneBox.rows]

/-- A changed side shape sends the entire column to a single output
with amplitude one. The inverse recovers the previous shape by meet. -/
theorem turn_detour {σ : Shape (n+1)} (ne : μ ≠ σ)
    (a : {a : Down μ // a.val.val ≤ σ.val}) (Q : Tableau σ) (v : Destination μ) :
    let b := detourEquiv ne a
    turn μ v (.inr ⟨a.val,⟨⟨σ,a.property⟩,Q⟩⟩) =
      if v = ⟨b.val,addLast b.property Q⟩ then 1 else 0 := by
  let b := detourEquiv ne a
  obtain ⟨c,W⟩ := v
  by_cases h : σ.val ≤ c.val.val
  · have hc : c = b.val := (detour_unique ne a.val a.property).unique h b.property
    subst c
    simp [turn, oldTurn, ne, b.property, b]
  · have hc : c ≠ b.val := fun e => h (e.symm ▸ b.property)
    have hv : (⟨c,W⟩ : Destination μ) ≠ ⟨b.val,addLast b.property Q⟩ :=
      fun e => hc (congrArg Sigma.fst e)
    exact (dif_neg h).trans (if_neg hv).symm

end Fourier.Young.Grid.Column
