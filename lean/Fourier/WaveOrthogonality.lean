import Fourier.ColumnFuture
import Fourier.ColumnWave

/-!
# Orthonormal signed waves at the final seam

Each tableau determines all its prefix diagrams. A prescribed strip
chain starting at the empty diagram has unit mass, by the one-strip
normalization at each step. The two chains at the far side of a
rectangle therefore define orthonormal vectors on full Fourier labels.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents DiagramWindow Edge Young Young.StripSeed Young.SignedInduction

variable {m n i j k r q : ℕ} {g : Geometry} {A : Shape m} {B : Shape n}
  {F G : ℕ → YoungDiagram}

private theorem extend_mass (e : n = m+k) {s : Strip.Orientation} (v : Valid s A.val B.val)
    (w : Tableau A → ℂ) :
    (∑ W : Tableau B, conj (ColumnInput.extend e v w W) * ColumnInput.extend e v w W) =
      ∑ V, conj (w V) * w V := by
  have diag (W : Tableau B) :
      conj (ColumnInput.extend e v w W) * ColumnInput.extend e v w W =
      ∑ V, ((vector v e V W ^ 2 : ℝ) : ℂ) * (conj (w V) * w V) := by
    rw [ColumnInput.extend,map_sum,Finset.sum_mul]
    refine Finset.sum_congr rfl fun V _ => ?_
    by_cases z : vector v e V W = 0
    · simp [z]
    rw [Finset.mul_sum,Fintype.sum_eq_single V]
    · simp only [map_mul,Complex.conj_ofReal,Complex.ofReal_pow]
      ring
    · intro U ne
      have hu : vector v e U W = 0 := by
        by_contra nz
        have ext₁ := vector_prefix v e V W z
        have ext₂ := vector_prefix v e U W nz
        exact ne (Tableau.ext fun i => (ext₂ ⟨i.val,by omega⟩ i rfl).symm.trans (ext₁ _ i rfl))
      simp [hu]
  simp_rw [diag]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun V _ => ?_
  rw [← Finset.sum_mul,← Complex.ofReal_sum,vector_norm,Complex.ofReal_one,one_mul]

theorem rowWave_mass (start : F 0 = ⊥)
    (links : ∀ u < i, Valid (g.sign (row u)) (F u) (F (u+1))) (tip : B.val = F i) :
    (∑ Y : Tableau B, conj (g.rowWave F i Y) * g.rowWave F i Y) = 1 := by
  induction i generalizing n with
  | zero =>
    obtain ⟨U⟩ := tableau_nonempty B
    have zero : n = 0 := by rw [← B.property,tip,start];rfl
    rw [Fintype.sum_eq_single U]
    · simp [rowWave,tip]
    · intro Y ne
      subst n
      exact (ne (Tableau.ext fun j => Fin.elim0 j)).elim
  | succ i ih =>
    let K : Shape (F i).card := ⟨F i,rfl⟩
    have v : Valid (g.sign (row i)) K.val B.val := by rw [tip]; exact links i (by omega)
    have le : (F i).card ≤ n := (size_le v.le).trans_eq B.property
    have eq := (Nat.add_sub_of_le le).symm
    simp_rw [fun Y => rowWave_extend (A := K) g F i Y eq v rfl tip]
    rw [extend_mass]
    exact ih (B := K) (fun t ht => links t (by omega)) rfl

private theorem rowWave_pre (Y : Tableau B) (h : g.rowWave F (i+1) Y ≠ 0) :
    ∃ le : (F i).card ≤ n, g.rowWave F i (take Y le).2 ≠ 0 := by
  rw [rowWave] at h
  split at h
  · split at h
    · rename_i le
      exact ⟨le,left_ne_zero_of_mul h⟩
    · contradiction
  · contradiction

theorem rowWave_unique (sizes : ∀ t ≤ i, (F t).card = (G t).card)
    (Y : Tableau B) (hf : g.rowWave F i Y ≠ 0) (hg : g.rowWave G i Y ≠ 0) :
    ∀ t ≤ i, F t = G t := by
  induction i generalizing n with
  | zero =>
    intro t ht
    obtain rfl : t = 0 := by omega
    rw [rowWave] at hf hg
    exact (of_not_not fun ne => hf (if_neg ne) : B.val = F 0).symm.trans
      (of_not_not fun ne => hg (if_neg ne))
  | succ i ih =>
    intro t ht
    rcases ht.eq_or_lt with he | lt
    · subst t
      have a : B.val = F (i+1) := of_not_not fun ne => hf (rowWave_other _ _ _ _ ne)
      have b : B.val = G (i+1) := of_not_not fun ne => hg (rowWave_other _ _ _ _ ne)
      exact a.symm.trans b
    · have a := rowWave_pre Y hf
      rw [sizes i (by omega)] at a
      obtain ⟨le,he⟩ := a
      obtain ⟨_,hg'⟩ := rowWave_pre Y hg
      exact ih (fun u hu => sizes u (by omega)) (take Y le).2 he hg' t (by omega)

namespace Seam

variable (x y : g.Seam r q q)

theorem end_bits : x.bits = y.bits := by
  funext u
  have h := u.property
  simp [remainingColumns] at h

theorem rows_valid (x : g.Seam r q j) (hi : i < r) :
    Valid (g.sign (row i)) (x.shape (r-i+j)) (x.shape (r-(i+1)+j)) := by
  have h := (x.link _ _ (seam_row q j hi)).1
  rw [show r-(i+1)+j+1 = r-i+j by omega] at h
  exact h

theorem end_shape (i : ℕ) (hi : r+q ≤ i) : x.shape i = g.right := by
  apply x.finish
  simp only [seam,List.length_append,cols,rows,List.length_map,List.length_range,
    List.length_reverse,List.length_range']
  omega

theorem end_unique {l : Label (g.rank q)}
    (hx : g.pairWave (fun i => x.shape (r-i+q)) x.shape r q l ≠ 0)
    (hy : g.pairWave (fun i => y.shape (r-i+q)) y.shape r q l ≠ 0) : x = y := by
  have hb := x.end_bits y
  have ext := Cut.same_card hb
  apply Cut.ext hb
  funext i
  by_cases small : i ≤ q
  · exact rowWave_unique (g := g.byColumn) (fun t _ => ext t) l.2.2
      (right_ne_zero_of_mul hx) (right_ne_zero_of_mul hy) i small
  by_cases large : r+q ≤ i
  · rw [x.end_shape i large,y.end_shape i large]
  have h := rowWave_unique (g := g) (F := fun t => x.shape (r-t+q))
    (G := fun t => y.shape (r-t+q)) (i := r) (fun t _ => ext _) l.2.1
    (left_ne_zero_of_mul hx) (left_ne_zero_of_mul hy) (r+q-i) (by omega)
  simpa only [show r-(r+q-i)+q = i by omega] using h


theorem raw_mass (x : g.Seam r q j) (left : g.left = ⊥) (right : g.right = ⊥) :
    (∑ l : Label (g.rank j),
      conj (g.pairWave (fun i => x.shape (r-i+j)) x.shape r j l) *
        g.pairWave (fun i => x.shape (r-i+j)) x.shape r j l) = 1 := by
  let B : Shape (g.rank j) := ⟨x.shape j,x.rank_eq⟩
  let F := fun i => x.shape (r-i+j)
  have row : (∑ Y : Tableau B, conj (g.rowWave F r Y) * g.rowWave F r Y) = 1 :=
    rowWave_mass (seam_empty x right (r+j) le_rfl) (fun _ h => x.rows_valid h)
      (by simp [B,F])
  have col : (∑ Z : Tableau B, conj (g.colWave x.shape j Z) * g.colWave x.shape j Z) = 1 :=
    rowWave_mass (g := g.byColumn) (x.start.trans left)
      (fun _ h => (x.completed h).1) rfl
  rw [Fintype.sum_sigma,Fintype.sum_eq_single B]
  · rw [Fintype.sum_prod_type]
    calc
      _ = (∑ Y : Tableau B, conj (g.rowWave F r Y) * g.rowWave F r Y) *
          ∑ Z : Tableau B, conj (g.colWave x.shape j Z) * g.colWave x.shape j Z := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun Y _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun Z _ => ?_
        simp only [pairWave,map_mul,F]
        ring
      _ = 1 := by rw [row,col,one_mul]
  · intro A ne
    have off : A.val ≠ x.shape j := fun h => ne (Subtype.ext h)
    refine Finset.sum_eq_zero fun p _ => ?_
    simp [pairWave,colWave,rowWave_other g.byColumn x.shape j p.2 off]

theorem end_orthogonal (left : g.left = ⊥) (right : g.right = ⊥) :
    (∑ l : Label (g.rank q),
      conj (g.pairWave (fun i => x.shape (r-i+q)) x.shape r q l) *
        g.pairWave (fun i => y.shape (r-i+q)) y.shape r q l) = if x = y then 1 else 0 := by
  by_cases he : x = y
  · subst y
    rw [if_pos rfl,x.raw_mass left right]
  · rw [if_neg he]
    refine Finset.sum_eq_zero fun l _ => ?_
    by_cases hx : g.pairWave (fun i => x.shape (r-i+q)) x.shape r q l = 0
    · rw [hx,map_zero,zero_mul]
    have hy : g.pairWave (fun i => y.shape (r-i+q)) y.shape r q l = 0 :=
      of_not_not fun hn => he (x.end_unique y hx hn)
    rw [hy,mul_zero]

end Seam

/-- A coordinate proof of Parseval for the synthesis of orthonormal
profiles. It applies to complex superpositions on both input indices. -/
theorem wave_parseval {I J : Type} [Fintype I] [Fintype J] [DecidableEq I] (W : I → J → ℂ)
    (orth : ∀ x y, (∑ t, conj (W x t) * W y t) = if x = y then 1 else 0)
    (u v : I → ℂ) :
    (∑ t, conj (∑ i, u i * W i t) * ∑ i, v i * W i t) = ∑ i, conj (u i) * v i := by
  simp only [map_sum,map_mul,Finset.sum_mul]
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  have inner (j : I) : (∑ t, conj (u i) * conj (W i t) * (v j * W j t)) =
      conj (u i) * v j * (if i = j then 1 else 0) := by
    rw [← orth,Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp_rw [inner]
  simp

end Fourier.RectangleSchedule.Geometry
