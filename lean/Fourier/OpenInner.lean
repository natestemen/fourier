import Fourier.OpenRectangle
import Fourier.RectangleProjection

/-!
# Inner products at arbitrary boundary tableaux

Each row or column chain preserves the inner product of the actual
incoming vectors. Distinct final cuts have disjoint tableau support.
This also handles cross terms between different endpoint registers.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents DiagramWindow Edge Young Young.StripSeed Young.SignedInduction

variable {m n i j k r q : ℕ} {g : Geometry} {A : Shape m} {B : Shape n}
  {F G : ℕ → YoungDiagram}

theorem extend_inner (e : n = m+k) {s : Strip.Orientation} (v : Valid s A.val B.val)
    (w w' : Tableau A → ℂ) :
    (∑ W : Tableau B, conj (ColumnInput.extend e v w W) * ColumnInput.extend e v w' W) =
      ∑ V, conj (w V) * w' V := by
  have diag (W : Tableau B) :
      conj (ColumnInput.extend e v w W) * ColumnInput.extend e v w' W =
      ∑ V, ((vector v e V W ^ 2 : ℝ) : ℂ) * (conj (w V) * w' V) := by
    rw [ColumnInput.extend,ColumnInput.extend,map_sum,Finset.sum_mul]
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

abbrev Fill (D : YoungDiagram) := Tableau (⟨D,rfl⟩ : Shape D.card)

def rootDot (D : YoungDiagram) (z t : Root) :=
  ∑ V : Fill D, conj (z D.card ⟨_,V⟩) * t D.card ⟨_,V⟩

def chainAmp (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ) (z : Root) (Y : Tableau B) :=
  g.rowWave F i Y * origin z Y (F 0).card

theorem chain_extend (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ)
    (z : Root) (Y : Tableau B) (e : n = m+k) (v : Valid (g.sign (row i)) A.val B.val)
    (old : A.val = F i) (new : B.val = F (i+1)) (le : (F 0).card ≤ m) :
    g.chainAmp F (i+1) z Y = ColumnInput.extend e v (g.chainAmp F i z) Y := by
  unfold chainAmp
  rw [rowWave_extend g F i Y e v old new,ColumnInput.extend,ColumnInput.extend,Finset.sum_mul]
  refine Finset.sum_congr rfl fun V _ => ?_
  by_cases h : vector v e V Y = 0
  · simp [h]
  rw [mul_assoc]
  unfold origin
  rw [ColumnStart.prefix_address v e h le]

private theorem chain_base {D : YoungDiagram} (eq : B.val = D) (z t : Root) :
    (∑ Y : Tableau B, conj (origin z Y D.card) * origin t Y D.card) = rootDot D z t := by
  obtain ⟨E,hE⟩ := B
  change E = D at eq
  subst E n
  simp only [rootDot,origin_eq _ _ (le_refl D.card),take_full]

theorem chain_inner (z t : Root)
    (links : ∀ u < i, Valid (g.sign (row u)) (F u) (F (u+1))) (tip : B.val = F i) :
    (∑ Y : Tableau B, conj (g.chainAmp F i z Y) * g.chainAmp F i t Y) =
      rootDot (F 0) z t := by
  induction i generalizing n with
  | zero =>
    simpa only [chainAmp,rowWave,if_pos tip,one_mul] using chain_base tip z t
  | succ i ih =>
    let K : Shape (F i).card := ⟨F i,rfl⟩
    have v : Valid (g.sign (row i)) K.val B.val := by rw [tip]; exact links i (by omega)
    have le : (F i).card ≤ n := (size_le v.le).trans_eq B.property
    have sizes (j : ℕ) (hj : j ≤ i) : (F 0).card ≤ (F j).card := by
      induction j with
      | zero => rfl
      | succ j h => exact (h (by omega)).trans (size_le (links j (by omega)).le)
    have eq := (Nat.add_sub_of_le le).symm
    simp_rw [fun a Y => chain_extend (A := K) g F i a Y eq v rfl tip (sizes i le_rfl)]
    rw [extend_inner]
    exact ih (B := K) (fun t ht => links t (by omega)) rfl

theorem end_inner (x : g.Seam r q q) (z w t u : Root) :
    (∑ l : Label (g.rank q), conj (rootedSeam x z w l) * rootedSeam x t u l) =
      rootDot g.right z t * rootDot g.left w u := by
  let B : Shape (g.rank q) := ⟨x.shape q,x.rank_eq⟩
  let F := fun i => x.shape (r-i+q)
  have row := chain_inner (B := B) (F := F) (g := g) (i := r)
    z t (fun _ h => x.rows_valid h) (by simp [B,F])
  have col := chain_inner (B := B) (F := x.shape) (g := g.byColumn) (i := q)
    w u (fun _ h => (x.completed h).1) rfl
  have right : F 0 = g.right := x.end_shape _ le_rfl
  rw [right] at row
  rw [x.start] at col
  rw [Fintype.sum_sigma,Fintype.sum_eq_single B]
  · rw [Fintype.sum_prod_type,← row,← col,Finset.sum_mul]
    refine Finset.sum_congr rfl fun Y _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun Z _ => ?_
    simp only [rootedSeam,rooted,chainAmp,colWave,F,x.start,map_mul]
    ring
  · intro A ne
    have off : A.val ≠ x.shape q := fun h => ne (Subtype.ext h)
    refine Finset.sum_eq_zero fun p _ => ?_
    simp [rootedSeam,rooted,colWave,rowWave_other g.byColumn x.shape q p.2 off]

theorem unroot {x : g.Seam r q q} {z w : Root} {l : Label (g.rank q)}
    (h : rootedSeam x z w l ≠ 0) : seamWave x l ≠ 0 :=
  mul_ne_zero (left_ne_zero_of_mul (left_ne_zero_of_mul h))
    (left_ne_zero_of_mul (right_ne_zero_of_mul h))

theorem openFinish_inner (x y : g.Cut (finalPath r q) []) (z w t u : Root) :
    (∑ l, conj (openFinish z w x l) * openFinish t u y l) =
      if x = y then rootDot g.right z t * rootDot g.left w u else 0 := by
  by_cases he : x = y
  · subst y
    rw [if_pos rfl]
    exact end_inner _ _ _ _ _
  rw [if_neg he]
  refine Finset.sum_eq_zero fun l _ => ?_
  by_cases h : openFinish z w x l = 0
  · simp [h]
  have ze : openFinish t u y l = 0 := by
    by_contra hn
    exact he ((g.lastSeam r q).symm.injective (Seam.end_unique _ _ (unroot h) (unroot hn)))
  rw [ze,mul_zero]

theorem wave_cross {I J : Type} [Fintype I] [Fintype J] [DecidableEq I]
    (W W' : I → J → ℂ) (c : ℂ)
    (orth : ∀ x y, (∑ t, conj (W x t) * W' y t) = if x = y then c else 0)
    (u v : I → ℂ) :
    (∑ t, conj (∑ i, u i * W i t) * ∑ i, v i * W' i t) = (∑ i, conj (u i) * v i) * c := by
  simp only [map_sum,map_mul,Finset.sum_mul]
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  have inner (j : I) : (∑ t, conj (u i) * conj (W i t) * (v j * W' j t)) =
      conj (u i) * v j * (if i = j then c else 0) := by
    rw [← orth,Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp_rw [inner]
  simp [mul_ite]

variable (signs : g.Opposite r q)

theorem remainder_inner {j : ℕ} (hj : j ≤ q) (u v : g.Seam r q j → ℂ) :
    (∑ y, conj (remainder signs hj u y) * remainder signs hj v y) =
      ∑ x, conj (u x) * v x := by
  rcases hj.eq_or_lt with e | lt
  · subst j
    rw [remainder_last,remainder_last]
    exact Equiv.sum_comp (g.lastSeam r q).symm (fun x => conj (u x) * v x)
  · rw [remainder_step signs lt u,remainder_step signs lt v]
    exact (remainder_inner (j := j+1) lt _ _).trans (advance_parseval signs lt u v)
termination_by q-j
decreasing_by omega

theorem openEncoded_inner (hj : j ≤ q) (z w t u : Root) (a b : g.Seam r q j → ℂ) :
    (∑ p, ∑ l, conj (openEncoded signs z w hj a p l) * openEncoded signs t u hj b p l) =
      (∑ x, conj (a x) * b x) * (rootDot g.right z t * rootDot g.left w u) := by
  rw [← Young.Cut.sweepAt_parseval (g.rank_rest hj)]
  simp_rw [open_suffix]
  rw [wave_cross _ _ _ (fun x y => openFinish_inner x y z w t u),remainder_inner]

end Fourier.RectangleSchedule.Geometry
