import Fourier.FrontierPhysical

/-!
# Normalization of the physical order coordinates

At every reachable seam the ordered encoding of a cut has squared
norm one. An arbitrary number of future hits is allowed. Their
normalization is determined by the factorial quotient of the current
strip length and the full row capacity.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Strip Young.StripSeed

variable {H k : ℕ} {s : Orientation} {A B : YoungDiagram}

namespace Draw


theorem rest_sq (s : Orientation) (u : Draw H) (fit : k ≤ H) :
    rest s u k ^ 2 = (k.factorial : ℝ) / H.factorial := by
  induction fit using Nat.decreasingInduction with
  | self => simp [rest, Nat.factorial_ne_zero]
  | of_succ i hi ih =>
    have hs : (s.phase ^ (i - (place u i).val)) ^ 2 = 1 := by
      rw [← pow_mul, Nat.mul_comm,pow_mul]
      cases s <;> simp [Orientation.phase]
    rw [rest_step _ _ hi, mul_pow, ih, weight, div_pow, hs,
      Real.sq_sqrt (by positivity), Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one]
    field_simp

theorem amplitude_norm (v : Valid s A B) (len : B.card = A.card+k) (fit : k ≤ H) :
    (∑ u : Draw H, amplitude s A B u ^ 2) = 1 := by
  let swap : Draw H × Perm (Fin k) ≃ Draw H × Perm (Fin k) :=
    (show Function.Involutive (fun t : Draw H × Perm (Fin k) =>
      (fill t.1 t.2,order t.1 k)) from
      fun t => Prod.ext (fill_restore t.1 t.2 fit) (order_fill t.1 t.2 fit)).toPerm
  have eq := Equiv.sum_comp swap (fun t => amplitude s A B t.1 ^ 2)
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type] at eq
  change (∑ u : Draw H, ∑ σ : Perm (Fin k), amplitude s A B (fill u σ) ^ 2) =
    ∑ u : Draw H, ∑ _ : Perm (Fin k), amplitude s A B u ^ 2 at eq
  have step (u : Draw H) : (∑ σ : Perm (Fin k), amplitude s A B (fill u σ) ^ 2) =
      (k.factorial : ℝ) / H.factorial := by
    simp only [amplitude_eq _ v len,mul_pow,rest_sq s _ fit,order_fill _ _ fit,
      ← Finset.mul_sum,s.norm (v.separated len),mul_one]
  simp only [step,Finset.sum_const,Finset.card_univ,Fintype.card_perm,Fintype.card_fin,
    card_draw,nsmul_eq_mul,← Finset.mul_sum] at eq
  have hH : (H.factorial : ℝ) ≠ 0 := by positivity
  have hk : (k.factorial : ℝ) ≠ 0 := by positivity
  rw [mul_div_cancel₀ _ hH] at eq
  exact mul_left_cancel₀ hk ((eq.symm).trans (mul_one _).symm)

end Draw


variable {g : Geometry} {a : Frontier} {cs : List Cell} {r q : ℕ}

private theorem row_occurs (ready : Ready r q a cs) (i : ℕ) :
    row i ∈ a ↔ i < r := by
  obtain ⟨_,_,path⟩ := ready
  rw [← path.perm.mem_iff]
  simp [initial,rows,cols]

/-- The product over a changing path is the product of one normalized
factor per public row, regardless of the locations of column edges. -/
theorem coeff_norm (ready : Ready r q a cs) (x : g.Cut a cs) :
    (∑ ω : g.Orders r, coeff x ω ^ 2) = 1 := by
  have occ (i : Fin r) : ∃ j, a[j]? = some (row i.val) :=
    List.mem_iff_getElem?.mp ((row_occurs ready _).mpr i.isLt)
  choose pos found using occ
  have inj : Function.Injective pos := by
    intro i j he
    have hi := found i
    rw [he,found j] at hi
    exact Fin.ext (Edge.row.inj (Option.some.inj hi.symm))
  let one (i : Fin r) (u : Draw (g.capacity (row i.val))) :=
    Draw.amplitude (g.sign (row i.val)) (x.shape (pos i+1)) (x.shape (pos i)) u
  have val (ω : g.Orders r) : coeff x ω = ∏ i : Fin r, one i (ω i) := by
    let J := Finset.univ.image pos
    have sub : J ⊆ Finset.range a.length := by
      intro j hj
      obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hj
      exact Finset.mem_range.mpr (List.getElem?_eq_some_iff.mp (found i)).choose
    have miss (j) (_ : j ∈ Finset.range a.length) (hj : j ∉ J) :
        edgeWeight ω a x.shape j = 1 := by
      unfold edgeWeight
      cases he : a[j]? with
      | none => rfl
      | some e =>
        cases e with
        | col t => rfl
        | row t =>
          let i : Fin r := ⟨t,(row_occurs ready t).mp (List.mem_of_getElem? he)⟩
          obtain ⟨_,ee⟩ := List.getElem?_eq_some_iff.mp he
          obtain ⟨_,ei⟩ := List.getElem?_eq_some_iff.mp (found i)
          have eq : pos i = j := ready.nodup.getElem_inj_iff.mp (ei.trans ee.symm)
          exact (hj (Finset.mem_image.mpr ⟨i,Finset.mem_univ _,eq⟩)).elim
    rw [coeff,← Finset.prod_subset sub miss]
    unfold J
    rw [Finset.prod_image inj.injOn]
    exact Finset.prod_congr rfl fun i _ => by rw [edgeWeight,found i]; simp only [draw_at]; rfl
  have norm (i : Fin r) : (∑ u, one i u ^ 2) = 1 := by
    have edge := x.link _ _ (found i)
    have le := size_le edge.1.le
    have cap := edge.2
    exact Draw.amplitude_norm edge.1
      (k := (x.shape (pos i)).card - (x.shape (pos i+1)).card)
      (Nat.add_sub_of_le le).symm (by omega)
  simp only [val,← Finset.prod_pow]
  rw [← Fintype.prod_sum (fun i u => one i u ^ 2)]
  simp only [norm, Finset.prod_const_one]

end Fourier.RectangleSchedule.Geometry
