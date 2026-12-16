import Fourier.Representation
import Fourier.BranchCount

/-!
# Restriction to the stabilizer of the last letter

The branching bijection identifies the last-letter restriction with the
direct sum of the smaller Young matrices, in the same real basis. This
also fixes the relative phase convention for all one-box embeddings.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young

open Contents Equiv

variable {n : ℕ}

private def keepLast (p : GroupN n) : Fin (n+1) → Fin (n+1) :=
  Fin.lastCases (Fin.last n) (fun i => (p i).castSucc)

private theorem keepLast_inv (p : GroupN n) : Function.LeftInverse (keepLast p⁻¹) (keepLast p) := by
  intro i
  cases i using Fin.lastCases <;> simp [keepLast]

/-- Embed a permutation by fixing the new final letter. -/
def fixLast (p : GroupN n) : GroupN (n+1) where
  toFun := keepLast p
  invFun := keepLast p⁻¹
  left_inv := keepLast_inv p
  right_inv := by simpa [Function.RightInverse] using keepLast_inv p⁻¹

theorem fixLast_cast (p : GroupN n) (i : Fin n) :
    fixLast p i.castSucc = (p i).castSucc := by
  change keepLast p i.castSucc = _
  simp [keepLast]

theorem fixLast_last (p : GroupN n) : fixLast p (Fin.last n) = Fin.last n := by
  change keepLast p (Fin.last n) = _
  simp [keepLast]

theorem fixLast_injective : Function.Injective (fixLast (n := n)) := by
  intro p q h
  apply Equiv.ext
  intro i
  exact Fin.castSucc_inj.mp ((fixLast_cast p i).symm.trans
    ((congrArg (fun f : GroupN (n+1) => f i.castSucc) h).trans (fixLast_cast q i)))

theorem fixLast_one : fixLast (1 : GroupN n) = 1 := by
  ext i
  cases i using Fin.lastCases <;> simp [fixLast_cast, fixLast_last]

theorem fixLast_mul (p q : GroupN n) : fixLast (p*q) = fixLast p * fixLast q := by
  ext i
  cases i using Fin.lastCases <;> simp [fixLast_cast, fixLast_last]

/-- The image consists of exactly the permutations fixing the final position. -/
theorem stabilizer {q : GroupN (n+1)} :
    q (Fin.last n) = Fin.last n ↔ ∃! p : GroupN n, fixLast p = q := by
  constructor
  · intro h
    have small (i : Fin n) : (q i.castSucc).val < n := by
      have he : q i.castSucc ≠ Fin.last n :=
        fun e => i.castSucc_ne_last (q.injective (e.trans h.symm))
      exact Fin.lt_def.mp (lt_of_le_of_ne (Fin.le_last _) he)
    let f : Fin n → Fin n := fun i => ⟨(q i.castSucc).val, small i⟩
    have cast (i : Fin n) : (f i).castSucc = q i.castSucc := rfl
    have inj : Function.Injective f := by
      intro i j he
      exact Fin.castSucc_inj.mp (q.injective ((cast i).symm.trans
        ((congrArg Fin.castSucc he).trans (cast j))))
    let p : GroupN n := Equiv.ofBijective f
      ((Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,rfl⟩)
    have eq : fixLast p = q := by
      apply Equiv.ext
      intro i
      cases i using Fin.lastCases with
      | last => rw [fixLast_last, h]
      | cast i => exact (fixLast_cast p i).trans (cast i)
    exact ⟨p, eq, fun r hr => fixLast_injective (hr.trans eq.symm)⟩
  · rintro ⟨p, rfl, _⟩
    exact fixLast_last p

private theorem swap_cast (i j k : Fin n) :
    swap i.castSucc j.castSucc k.castSucc = (swap i j k).castSucc := by
  simp only [swap_apply_def, Fin.castSucc_inj]
  split_ifs <;> rfl

private theorem swap_last (i j : Fin n) :
    swap i.castSucc j.castSucc (Fin.last n) = Fin.last n :=
  swap_apply_of_ne_of_ne i.castSucc_ne_last.symm j.castSucc_ne_last.symm

theorem fixLast_swap (i j : Fin n) : fixLast (swap i j) = swap i.castSucc j.castSucc := by
  ext k
  cases k using Fin.lastCases with
  | last => rw [fixLast_last, swap_last]
  | cast k => rw [fixLast_cast, swap_cast]

variable {μ κ : Shape n} {ν : Shape (n+1)}

/-- Isometric inclusion on the computational tableau basis. -/
def addLast (h : μ.val ≤ ν.val) (T : Tableau μ) : Tableau ν := branchEquiv ν ⟨μ,T,h⟩

theorem addLast_box (h : μ.val ≤ ν.val) (T : Tableau μ) (i : Fin n) :
    (addLast h T).box i.castSucc = T.box i :=
  branchEquiv_box ν ⟨μ,T,h⟩ i

theorem addLast_injective (h : μ.val ≤ ν.val) : Function.Injective (addLast h) := by
  intro S T e
  apply Tableau.ext
  intro i
  rw [← addLast_box h S i, ← addLast_box h T i, e]

theorem addLast_ne (h : μ.val ≤ ν.val) (k : κ.val ≤ ν.val) (hne : μ ≠ κ)
    (S : Tableau μ) (T : Tableau κ) : addLast h S ≠ addLast k T := by
  intro e
  exact hne (congrArg Sigma.fst ((branchEquiv ν).injective e))

private theorem added_cell (h : μ.val ≤ ν.val) (S T : Tableau μ) :
    (addLast h S).box (Fin.last n) = (addLast h T).box (Fin.last n) := by
  obtain ⟨k,hk⟩ := ((addLast h T).mem_iff _).mp ((addLast h S).val (Fin.last n)).property
  cases k using Fin.lastCases with
  | last => exact hk.symm
  | cast i =>
    rw [addLast_box] at hk
    obtain ⟨j,hj⟩ := (S.mem_iff (T.box i)).mp (T.val i).property
    rw [← addLast_box h S j] at hj
    exact ((Fin.castSucc_ne_last j) ((addLast h S).box_injective (hj.trans hk))).elim

private theorem addLast_eigen (h : μ.val ≤ ν.val) (T : Tableau μ) (i : Fin n) :
    eigen ν (addLast h T) i.castSucc = eigen μ T i := by
  simp only [eigen, Tableau.content, addLast_box]

private theorem flip_iff (h : μ.val ≤ ν.val) (S T : Tableau μ) (i j : Fin n) :
    eigen ν (addLast h T) = Word.flip i.castSucc j.castSucc (eigen ν (addLast h S)) ↔
    eigen μ T = Word.flip i j (eigen μ S) := by
  constructor
  · intro e
    funext k
    simpa only [Word.flip, swap_cast, addLast_eigen] using congrFun e k.castSucc
  · intro e
    funext k
    cases k using Fin.lastCases with
    | last => simp only [Word.flip, swap_last, eigen, Tableau.content, added_cell h T S]
    | cast k => simpa only [Word.flip, swap_cast, addLast_eigen] using congrFun e k

theorem generator_restrict (h : μ.val ≤ ν.val) (S T : Tableau μ) (i j : Fin n) :
    generator ν i.castSucc j.castSucc (addLast h S) (addLast h T) = generator μ i j S T := by
  simp only [generator, Matrix.of_apply, (addLast_injective h).eq_iff,
    Word.gap, addLast_eigen, flip_iff]

theorem generator_cross (h : μ.val ≤ ν.val) (k : κ.val ≤ ν.val) (hne : μ ≠ κ)
    (S : Tableau μ) (T : Tableau κ) {i j : Fin n} (hij : i.val + 1 = j.val) :
    generator ν i.castSucc j.castSucc (addLast h S) (addLast k T) = 0 := by
  by_contra hn
  have hb (a : Fin n) : S.box a = T.box (swap i j a) := by
    have eq := generator_support (i := i.castSucc) (j := j.castSucc) hij _ _
      (addLast_ne h k hne S T) hn a.castSucc
    simpa only [swap_cast, addLast_box] using eq
  apply hne
  apply Subtype.ext
  apply SetLike.ext
  intro c
  rw [S.mem_iff, T.mem_iff]
  constructor
  · rintro ⟨a, rfl⟩
    exact ⟨_, (hb a).symm⟩
  · rintro ⟨a, rfl⟩
    exact ⟨swap i j a, by rw [hb, swap_apply_self]⟩

/-- The rectangular inclusion matrix is a basis-vector injection. -/
def inclusion (h : μ.val ≤ ν.val) : Matrix (Tableau ν) (Tableau μ) ℝ :=
  Matrix.of fun U T => if U = addLast h T then 1 else 0

private theorem take_column (h : μ.val ≤ ν.val) (A : Matrix (Tableau ν) (Tableau ν) ℝ)
    (S : Tableau ν) (T : Tableau μ) : (A * inclusion h) S T = A S (addLast h T) := by
  simp [Matrix.mul_apply, inclusion, mul_ite]

private theorem put_row (h : μ.val ≤ ν.val) (A : Matrix (Tableau μ) (Tableau μ) ℝ)
    (S T : Tableau μ) : (inclusion h * A) (addLast h S) T = A S T := by
  simp [Matrix.mul_apply, inclusion, (addLast_injective h).eq_iff, ite_mul]

private theorem put_row_other (h : μ.val ≤ ν.val) (k : κ.val ≤ ν.val) (hne : κ ≠ μ)
    (A : Matrix (Tableau μ) (Tableau μ) ℝ) (S : Tableau κ) (T : Tableau μ) :
    (inclusion h * A) (addLast k S) T = 0 := by
  simp [Matrix.mul_apply, inclusion, addLast_ne k h hne S]

theorem generator_inclusion (h : μ.val ≤ ν.val) (i j : Fin n) (hij : i.val + 1 = j.val) :
    generator ν i.castSucc j.castSucc * inclusion h = inclusion h * generator μ i j := by
  ext U T
  obtain ⟨⟨κ,S,k⟩,rfl⟩ := (branchEquiv ν).surjective U
  change (generator ν i.castSucc j.castSucc * inclusion h) (addLast k S) T =
    (inclusion h * generator μ i j) (addLast k S) T
  rw [take_column]
  by_cases he : κ = μ
  · subst κ
    rw [generator_restrict h, put_row]
  · rw [generator_cross k h he S T hij, put_row_other h k he]

/-- Intertwining for the complete stabilizer action. -/
theorem restriction (h : μ.val ≤ ν.val) (p : GroupN n) :
    (representation (n+1)).rep ν (fixLast p) * inclusion h =
      inclusion h * (representation n).rep μ p := by
  induction p using Fourier.PermLift.induction with
  | one => rw [fixLast_one, (representation _).one, (representation _).one,
      Matrix.one_mul, Matrix.mul_one]
  | step p i j hij ih =>
    rw [fixLast_mul, fixLast_swap, (representation _).mul, (representation _).mul,
      representation_swap ν _ _ hij, representation_swap μ _ _ hij, Matrix.mul_assoc,
      generator_inclusion h i j hij, ← Matrix.mul_assoc, ih, Matrix.mul_assoc]

/-- The restriction block of the larger matrix is exactly the smaller one. -/
theorem restriction_same (h : μ.val ≤ ν.val) (S T : Tableau μ) (p : GroupN n) :
    (representation (n+1)).rep ν (fixLast p) (addLast h S) (addLast h T) =
      (representation n).rep μ p S T := by
  rw [← take_column h ((representation (n+1)).rep ν (fixLast p)), restriction, put_row]

/-- Distinct predecessors give orthogonal blocks with zero cross entries. -/
theorem restriction_other (h : μ.val ≤ ν.val) (k : κ.val ≤ ν.val) (hne : μ ≠ κ)
    (S : Tableau μ) (T : Tableau κ) (p : GroupN n) :
    (representation (n+1)).rep ν (fixLast p) (addLast h S) (addLast k T) = 0 := by
  rw [← take_column k ((representation (n+1)).rep ν (fixLast p)), restriction, put_row_other k h hne]

end Fourier.Young
