import Fourier.OutputJoin

/-!
# Completeness of the two signed output legs

An arbitrary matrix with columns in L and rows in R lies in the span
of products. A left inverse of the inclusion of L is used only in the
proof of membership. The actual coefficients are the adjoint of the
orthonormal endpoint embedding.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.EndSpace
open Young Young.StripSeed Contents Young.Cut.Panel Edge

variable {g : Geometry} {q r n : ℕ}

def tensor (B : Shape n) : (Tableau B → ℂ) →ₗ[ℂ] (Tableau B → ℂ) →ₗ[ℂ] (Label n → ℂ) where
  toFun x := {
    toFun y := pack B (fun U V => x U * y V)
    map_add' := by
      intro a b
      funext l
      simp only [pack,Pi.add_apply]
      split <;> simp [mul_add]
    map_smul' := by
      intro c a
      funext l
      simp only [pack,Pi.smul_apply,RingHom.id_apply]
      split <;> simp [mul_left_comm] }
  map_add' := by
    intro a b
    apply LinearMap.ext
    intro y
    funext l
    simp only [LinearMap.coe_mk,AddHom.coe_mk,LinearMap.add_apply,Pi.add_apply,pack]
    split <;> simp [add_mul]
  map_smul' := by
    intro c a
    apply LinearMap.ext
    intro y
    funext l
    simp only [LinearMap.coe_mk,AddHom.coe_mk,LinearMap.smul_apply,Pi.smul_apply,RingHom.id_apply,pack]
    split <;> simp [mul_assoc]

abbrev image (g : Geometry) (r q : ℕ) :=
  LinearMap.range (Wave.synth (endProfile (g := g) (r := r) (q := q)))

variable {B : Shape (g.rank q)} {T : Fill g.right} {U : Fill g.left}

theorem product_mem {x y : Tableau B → ℂ}
    (hx : x ∈ Submodule.span ℂ (Young.Cut.Panel.chains g r B T))
    (hy : y ∈ Submodule.span ℂ (Young.Cut.Panel.chains (vertical g) q B U)) :
    tensor B x y ∈ image g r q := by
  have sub : Submodule.span ℂ (Young.Cut.Panel.chains g r B T) ≤
      (image g r q).comap ((tensor B).flip y) := by
    apply Submodule.span_le.mpr
    rintro z ⟨F,f,rfl⟩
    let w := (g.chainAmp F r (singleRoot T) : Tableau B → ℂ)
    have sub' : Submodule.span ℂ (Young.Cut.Panel.chains (vertical g) q B U) ≤
        (image g r q).comap (tensor B w) := by
      apply Submodule.span_le.mpr
      rintro z ⟨G,d,rfl⟩
      refine ⟨Pi.single (endpoint f d T U) 1,?_⟩
      rw [Wave.synth_one,packed]
      rfl
    exact sub' hy
  exact sub hx

theorem matrix_mem (M : Tableau B → Tableau B → ℂ)
    (hx : ∀ Z, (fun Y => M Y Z) ∈ Submodule.span ℂ (Young.Cut.Panel.chains g r B T))
    (hy : ∀ Y, M Y ∈ Submodule.span ℂ (Young.Cut.Panel.chains (vertical g) q B U)) :
    pack B M ∈ image g r q := by
  let L := Submodule.span ℂ (Young.Cut.Panel.chains g r B T)
  obtain ⟨P,hP⟩ := L.subtype.exists_leftInverse_of_injective L.ker_subtype
  let d := fun Y : Tableau B => (Pi.single Y 1 : Tableau B → ℂ)
  have id (Z : Tableau B) : ∑ Y, M Y Z • (P (d Y)).val = fun Y => M Y Z := by
    change ∑ Y, M Y Z • (L.subtype.comp P) (d Y) = _
    simp only [← map_smul,← map_sum]
    have sum : ∑ Y, M Y Z • d Y = (fun Y => M Y Z) := by
      funext Y
      simp [Finset.sum_apply,d,Pi.single_apply]
    rw [sum]
    exact congrArg L.subtype (DFunLike.congr_fun hP ⟨_,hx Z⟩)
  have expand : pack B M = ∑ Y, tensor B (P (d Y)).val (M Y) := by
    funext l
    obtain ⟨C,W,Z⟩ := l
    rw [Finset.sum_apply]
    by_cases e : C = B
    · subst C
      simpa [pack,tensor,Finset.sum_apply,mul_comm] using (congrFun (id Z) W).symm
    · simp [pack,tensor,e]
  rw [expand]
  exact Submodule.sum_mem _ fun Y _ => product_mem (P (d Y)).property (hy Y)

/-- A prescribed pair of exterior tableaux and internal swaps in each
run are enough. The vector may be entangled across shapes and both legs. -/
structure Supported (g : Geometry) (r q : ℕ) (T : Fill g.right) (U : Fill g.left)
    (z : Label (g.rank q) → ℂ) : Prop where
  base : ∀ l, z l ≠ 0 → Extends T l.2.1 ∧ Extends U l.2.2
  rows : ∀ a < r, ∀ i j : Fin (g.rank q), rowRank g a ≤ i.val →
    j.val < rowRank g (a+1) → i.val+1 = j.val →
    Young.Cut.left (Equiv.swap i j) z = ((g.sign (row a)).phase : ℂ) • z
  cols : ∀ a < q, ∀ i j : Fin (g.rank q), g.rank a ≤ i.val →
    j.val < g.rank (a+1) → i.val+1 = j.val →
    Young.Cut.right (Equiv.swap i j) z = ((g.sign (col a)).phase : ℂ) • z

theorem full (last : g.rank q = rowRank g r) {z : Label (g.rank q) → ℂ}
    (h : Supported g r q T U z) : z ∈ image g r q := by
  let M := fun (A : Shape (g.rank q)) (Y Z : Tableau A) => z ⟨A,Y,Z⟩
  have e : z = ∑ A, pack A (M A) := by
    funext l
    obtain ⟨A,Y,Z⟩ := l
    rw [Finset.sum_apply,Fintype.sum_eq_single A]
    · simp [pack,M]
    · intro B ne
      simp [pack,Ne.symm ne]
  rw [e]
  refine Submodule.sum_mem _ fun A _ => matrix_mem (T := T) (U := U) (M A) ?_ ?_
  · intro Z
    refine signed_span (g := g) (B := A) T last _ (fun Y nz => (h.base ⟨A,Y,Z⟩ nz).1) ?_
    intro a ha i j lo hi adj
    funext Y
    exact congrFun (h.rows a ha i j lo hi adj) ⟨A,Y,Z⟩
  · intro Y
    refine signed_span (g := vertical g) (B := A) U (vertical_rank g q).symm _ (fun Z nz => (h.base ⟨A,Y,Z⟩ nz).2) ?_
    intro a ha i j lo hi adj
    rw [vertical_rank] at lo hi
    funext Z
    exact congrFun (h.cols a ha i j lo hi adj) ⟨A,Y,Z⟩

theorem complete (last : g.rank q = rowRank g r) {z : Label (g.rank q) → ℂ}
    (h : Supported g r q T U z) :
    boundaryOutput (g := g) (r := r) (q := q) (Wave.read endProfile z) = z :=
  (end_orthonormal.fixed _).mpr (full last h)

end Fourier.RectangleSchedule.Geometry.EndSpace
