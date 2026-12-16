import Fourier.PieriElement

/-!
# Restrict a signed crossing to an emitted branch

Project an actual Young vector to any prescribed penultimate shape.
The restricted vector has a fixed earlier prefix and transforms by the
same character on all the intervening positions. This holds before we
know whether that shape supports the character.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.PieriProjection
open Contents Strip Equiv PieriMove PieriDetour StripSeed

variable {m n h : ℕ} {s : Orientation} {κ : Shape m} {L : Shape (m+1)}
  {ν : Shape n} {μ : Shape (n+1)} {a b : Cell}

def branch (e : ν.val ≤ μ.val) (F : Tableau μ → ℝ) : Tableau ν → ℝ :=
  fun S => F (addLast e S)

theorem branch_eq (e : ν.val ≤ μ.val) (F : Tableau μ → ℝ) :
    branch e F = (inclusion e)ᵀ *ᵥ F := by
  funext S
  simp [branch, Matrix.mulVec, dotProduct, inclusion]

theorem branch_action (e : ν.val ≤ μ.val) (p : GroupN n) (F : Tableau μ → ℝ) :
    branch e ((representation _).rep μ (fixLast p) *ᵥ F) =
      (representation _).rep ν p *ᵥ branch e F := by
  have he := congrArg Matrix.transpose (restriction e p⁻¹)
  have inv : fixLast p⁻¹ = (fixLast p)⁻¹ := by
    apply eq_inv_of_mul_eq_one_left
    rw [← fixLast_mul, inv_mul_cancel, fixLast_one]
  rw [inv, (representation _).inv, (representation _).inv,
    Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.transpose_transpose] at he
  rw [branch_eq, branch_eq, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, he]

theorem lifted_inclusion (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
    (f : Adds ν.val μ.val b) :
    lifted v len T f = inclusion f.le *ᵥ vector v len T := by
  funext U
  obtain ⟨⟨A,S,g⟩,rfl⟩ := (branchEquiv μ).surjective U
  change lifted v len T f (addLast g S) = (inclusion f.le *ᵥ vector v len T) (addLast g S)
  by_cases eq : A = ν
  · subst A
    simp [lifted_apply, Matrix.mulVec, dotProduct, inclusion, (addLast_injective f.le).eq_iff]
  · simp [lifted_other v len T f g eq S, Matrix.mulVec, dotProduct, inclusion,
      addLast_ne g f.le eq S]

theorem branch_overlap (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
    (f : Adds ν.val μ.val b) (F : Tableau μ → ℝ) :
    vector v len T ⬝ᵥ branch f.le F = lifted v len T f ⬝ᵥ F := by
  rw [branch_eq, lifted_inclusion, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- A suffix permutation fixing earlier letters preserves the boxes of
the earlier tableau. Here only the cycle used by the local move is needed. -/
theorem move_prefix (μ : Shape (n+1)) (r : Fin (n+1)) (U V : Tableau μ)
    (nz : mat μ (move r) U V ≠ 0) (i : Fin (n+1)) (hi : i < r) :
    U.box i = V.box i := by
  induction r using Fin.reverseInduction generalizing U V with
  | last =>
    simp only [PieriMove.move, Grid.cycle_stop, inv_one, mat, (representation _).one, Matrix.one_apply] at nz
    split at nz
    · subst V; rfl
    · contradiction
  | cast j ih =>
    rw [move_step, mat, (representation _).mul, representation_swap μ _ _ rfl,
      Matrix.mul_apply] at nz
    obtain ⟨W,_,hw⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
    rw [ih U W (left_ne_zero_of_mul hw) (hi.trans (by simp))]
    by_cases eq : W = V
    · rw [eq]
    have he := generator_support (i := j.castSucc) (j := j.succ) rfl W V eq
      (right_ne_zero_of_mul hw) i
    rwa [swap_apply_of_ne_of_ne hi.ne (hi.trans (by simp)).ne] at he

/-- Signed character on the penultimate branch, expressed in the
generators of the smaller representation. -/
theorem branch_signed (e : ν.val ≤ μ.val) {F : Tableau μ → ℝ}
    (hs : Signed μ s.phase m n F) (i j : Fin n) (adj : i.val + 1 = j.val) (lo : m ≤ i.val) :
    generator ν i j *ᵥ branch e F = s.phase • branch e F := by
  have hv := hs i.castSucc j.castSucc adj lo j.isLt
  rw [← representation_swap ν i j adj, ← branch_action, fixLast_swap]
  rw [mat] at hv
  rw [hv]
  rfl

theorem signed_vector {k : ℕ} {A : Shape k}
    (w : Valid s A.val μ.val) (len : n+1 = k+h) (U : Tableau A) :
    Signed μ s.phase k (n+1) (vector w len U) := by
  exact signed_interval _ _ _ _ (w.separated _) (fun _ => rfl) len.symm

theorem star_signed (e : ν.val ≤ μ.val) (w : Valid s κ.val μ.val)
    (len : n+1 = m+h) (T : Tableau κ) (i j : Fin n) (adj : i.val + 1 = j.val) (lo : m ≤ i.val) :
    generator ν i j *ᵥ branch e (vector w len T) = s.phase • branch e (vector w len T) := by
  exact branch_signed e (s := s) (m := m)
    (fun u v he hl hu => signed_vector w len T u v he hl v.isLt) i j adj lo

theorem star_prefix (e : ν.val ≤ μ.val) (w : Valid s κ.val μ.val)
    (len : n+1 = m+h) (T : Tableau κ) (S : Tableau ν) (nz : branch e (vector w len T) S ≠ 0)
    (i : Fin n) (j : Fin m) (hi : i.val = j.val) : S.box i = T.box j := by
  rw [← addLast_box e S]
  exact vector_prefix w len T (addLast e S) nz i.castSucc j hi

def moved (w : Valid s L.val μ.val) (old : Adds κ.val L.val a) (len : n = m+h)
    (T : Tableau κ) : Tableau μ → ℝ :=
  mat μ (PieriMove.move ⟨m, Nat.lt_succ_of_le (Nat.le.intro len.symm)⟩) *ᵥ
    vector w (show n+1 = m+1+h by rw [len, Nat.add_right_comm m h 1]) (addLast old.le T)

theorem moved_signed (w : Valid s L.val μ.val) (old : Adds κ.val L.val a) (len : n = m+h)
    (T : Tableau κ) : Signed μ s.phase m n (moved w old len T) := by
  by_cases lt : m < n
  · exact shifted (m := ⟨m,lt⟩)
      (signed_vector w (show n+1 = m+1+h by omega) (addLast old.le T))
  · intro i j adj lo hi
    omega

theorem old_signed (e : ν.val ≤ μ.val) (w : Valid s L.val μ.val)
    (old : Adds κ.val L.val a) (len : n = m+h) (T : Tableau κ)
    (i j : Fin n) (adj : i.val + 1 = j.val) (lo : m ≤ i.val) :
    generator ν i j *ᵥ branch e (moved w old len T) = s.phase • branch e (moved w old len T) :=
  branch_signed e (moved_signed w old len T) i j adj lo

theorem old_prefix (e : ν.val ≤ μ.val) (w : Valid s L.val μ.val)
    (old : Adds κ.val L.val a) (len : n = m+h) (T : Tableau κ) (S : Tableau ν)
    (nz : branch e (moved w old len T) S ≠ 0)
    (i : Fin n) (j : Fin m) (hi : i.val = j.val) : S.box i = T.box j := by
  rw [branch, moved, Matrix.mulVec, dotProduct] at nz
  obtain ⟨U,_,hu⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have hf := move_prefix μ ⟨m,by omega⟩ (addLast e S) U (left_ne_zero_of_mul hu) i.castSucc
    (by change i.val < m; omega)
  rw [addLast_box] at hf
  rw [hf, vector_prefix w (show n+1 = m+1+h by omega) (addLast old.le T) U
    (right_ne_zero_of_mul hu) i.castSucc j.castSucc hi, addLast_box]

end Fourier.Young.PieriProjection
