import Fourier.SingletonFourier

/-!
# Exact coordinates at a straight singleton cut

After j columns the unprocessed mask and the two tableaux of size j
give a complete set of coordinates. Every wave is a single basis vector
of amplitude one. Its row tableau skips exactly the pending rows,
while its column tableau grows at every position.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Contents Young Young.StripSeed Young.SignedInduction Strip Triangular

variable {s : Orientation} {n m i j k : ℕ} {A : Shape m} {B : Shape n}
  {F : ℕ → YoungDiagram} {g : Geometry}

private theorem atom_nz (d : Orientation) (V : Tableau A) (Y : Tableau B) (h : n ≤ m+1)
    (ext : Extends V Y) (nz : rowAtom d V Y ≠ 0) : rowAtom d V Y = 1 := by
  have le : m ≤ n := by
    by_contra no
    exact nz (by rw [rowAtom,dif_neg no])
  have v : Valid d A.val B.val := by
    by_contra no
    exact nz (by rw [rowAtom,dif_pos le,dif_neg no])
  rcases le.eq_or_lt with eq | lt
  · obtain ⟨τ,legal,he⟩ := ordered_surjective v (show n = m+0 by omega) V Y ext
    rw [rowAtom_eq V Y v (show n = m+0 by omega),← he,ordered_coeff v _ V τ legal,
      show τ = 1 from Subsingleton.elim _ _]
    cases d <;> simp [Orientation.coeff,H,Triangular.V,root]
  · exact one_atom _ _ _ (by omega) v ext

private theorem tip_of_ne (Y : Tableau B) (nz : g.rowWave F i Y ≠ 0) : B.val = F i :=
  of_not_not fun ne => nz (rowWave_other g F i Y ne)

private theorem lower (Y : Tableau B) (nz : g.rowWave F (i+1) Y ≠ 0) :
    ∃ le : (F i).card ≤ n, g.rowWave F i (take Y le).2 ≠ 0 ∧
      rowAtom (g.sign (row i)) (take Y le).2 Y ≠ 0 := by
  have tip := tip_of_ne Y nz
  rw [rowWave,if_pos tip] at nz
  split at nz
  · exact ⟨_,left_ne_zero_of_mul nz,right_ne_zero_of_mul nz⟩
  · contradiction

theorem row_unit (small : ∀ t < i, (F (t+1)).card ≤ (F t).card + 1)
    (Y : Tableau B) (nz : g.rowWave F i Y ≠ 0) : g.rowWave F i Y = 1 := by
  induction i generalizing n with
  | zero => rw [rowWave,if_pos (tip_of_ne Y nz)]
  | succ i ih =>
    have tip := tip_of_ne Y nz
    obtain ⟨le,pre,step⟩ := lower Y nz
    have len : n ≤ (F i).card + 1 := by rw [← B.property,tip]; exact small i (by omega)
    rw [rowWave,if_pos tip,dif_pos le]
    exact (congrArg₂ (· * ·) (ih (fun t ht => small t (by omega)) _ pre)
      (atom_nz _ _ _ len (take_extends Y le) step)).trans (one_mul _)

/-- Nonzero support reads the true prefix at each active rank,
even when consecutive rows have the same rank. -/
theorem row_prefix (Y : Tableau B) (nz : g.rowWave F i Y ≠ 0) (hk : k ≤ i) :
    ∃ le : (F k).card ≤ n, (take Y le).1.val = F k := by
  induction i generalizing n with
  | zero =>
    obtain rfl : k = 0 := by omega
    have tip := tip_of_ne Y nz
    have len : (F 0).card = n := tip ▸ B.property
    rw [len]
    exact ⟨le_rfl,by rw [take_full,tip]⟩
  | succ i ih =>
    rcases hk.eq_or_lt with eq | lt
    · subst k
      have tip := tip_of_ne Y nz
      have len : (F (i+1)).card = n := tip ▸ B.property
      rw [len]
      exact ⟨le_rfl,by rw [take_full,tip]⟩
    · obtain ⟨le,pre,_⟩ := lower Y nz
      obtain ⟨h,he⟩ := ih _ pre (by omega)
      rw [DiagramWindow.RowPath.take_take] at he
      exact ⟨_,he⟩

abbrev State (s : Orientation) (n j : ℕ) := (grid s).Seam n n j
abbrev Raw (s : Orientation) (n j : ℕ) :=
  (grid s).Pending n j × Label ((grid s).rank j)

variable (X : State s n j) (hj : j ≤ n)

theorem row_small (hi : i < n) :
    (X.shape (n-(i+1)+j)).card ≤ (X.shape (n-i+j)).card + 1 := by
  have h := (X.link _ _ (seam_row n j hi)).2
  rw [show n-(i+1)+j+1 = n-i+j by omega] at h
  exact (Nat.le_add_right _ _).trans_eq h

theorem column_small (hi : i < j) : (X.shape (i+1)).card ≤ (X.shape i).card + 1 :=
  (Seam.completed X hi).2.le

theorem wave_one : ∃ l : Label ((grid s).rank j), seamWave X l = 1 := by
  obtain ⟨l,_,hl⟩ := Finset.exists_ne_zero_of_sum_ne_zero
    (show (∑ l : Label ((grid s).rank j), conj (seamWave X l) * seamWave X l) ≠ 0 by
      rw [seamWave_mass rfl rfl];exact one_ne_zero)
  have nz := right_ne_zero_of_mul hl
  refine ⟨l,?_⟩
  rw [seamWave,pairWave,colWave] at nz ⊢
  rw [row_unit (F := fun i => X.shape (n-i+j)) (fun t ht => row_small X ht)
        _ (left_ne_zero_of_mul nz),
      row_unit (g := (grid s).byColumn) (F := X.shape) (fun t ht => column_small X ht)
        _ (right_ne_zero_of_mul nz),one_mul]

def word : Label ((grid s).rank j) := (wave_one X).choose

def mask (hj : j ≤ n) (X : State s n j) : (grid s).Pending n j := (future_one hj X).choose

theorem wave_at : seamWave X (word X) = 1 := (wave_one X).choose_spec

theorem mask_at : future (signs s n) hj X (mask hj X)  = 1 := (future_one hj X).choose_spec

theorem row_read (hi : i ≤ n) :
    ∃ le : (X.shape (n-i+j)).card ≤ (grid s).rank j,
      (take (word X).2.1 le).1.val = X.shape (n-i+j) :=
  row_prefix (g := grid s) (F := fun t => X.shape (n-t+j)) (word X).2.1
    (left_ne_zero_of_mul ((wave_at X).trans_ne one_ne_zero)) hi

theorem column_read (hi : i ≤ j) :
    ∃ le : (X.shape i).card ≤ (grid s).rank j,
      (take (word X).2.2 le).1.val = X.shape i :=
  row_prefix (g := (grid s).byColumn) (F := X.shape) (word X).2.2
    (right_ne_zero_of_mul ((wave_at X).trans_ne one_ne_zero)) hi

def raw (hj : j ≤ n) (X : State s n j) : Raw s n j := (mask hj X,word X)

theorem encoded_delta (u : Raw s n j) :
    encodeSeam (signs s n) hj X u.1 u.2 = if u = raw hj X then 1 else 0 := by
  have e := unit_hit (fun v : Raw s n j => encodeSeam (signs s n) hj X v.1 v.2)
    (raw hj X) (by
      rw [Fintype.sum_prod_type]
      exact (encodeSeam_orthogonal _ rfl rfl hj X X).trans (if_pos rfl))
    (by simp [encodeSeam,raw,mask_at,wave_at])
  exact (congrFun e u).trans (Pi.single_apply _ _ _)


theorem raw_injective : Function.Injective (raw (s := s) hj) := by
  intro X Y h
  by_contra ne
  have eq : encodeSeam (signs s n) hj X = encodeSeam (signs s n) hj Y := by
    funext a l
    exact (encoded_delta X hj (a,l)).trans ((h ▸ rfl : (if (a,l) = raw hj X then (1 : ℂ) else 0) =
      (if (a,l) = raw hj Y then 1 else 0)).trans (encoded_delta Y hj (a,l)).symm)
  have e := encodeSeam_orthogonal (signs s n) rfl rfl hj X Y
  rw [eq,encodeSeam_orthogonal (signs s n) rfl rfl,if_pos rfl,if_neg ne] at e
  exact one_ne_zero e

private theorem card_rel {I J : Type} [Fintype I] [Fintype J]
    (e : (I → ℂ) ≃ₗ[ℂ] (J → ℂ)) : Fintype.card I = Fintype.card J := by
  simpa only [Module.finrank_fintype_fun_eq_card] using e.finrank_eq

theorem total_rank (s : Orientation) (hj : j ≤ n) :
    (grid s).rank j + (grid s).rest n j = n :=
  ((grid s).rank_rest hj).symm.trans (rank_eq s n)

include hj in
theorem raw_card : Fintype.card (State s n j) = Fintype.card (Raw s n j) := by
  let p := seamPath n hj
  let z : Splits n n (grid s).basis := splits (signs s n)
  let e : (State s n j → ℂ) ≃ₗ[ℂ] ((grid s).Cut (finalPath n n) [] → ℂ) :=
    { toLinearMap := p.product (compressed z)
      invFun := p.undo z
      left_inv := p.undo_product z
      right_inv := p.product_undo z }
  calc
    _ = Fintype.card ((grid s).Cut (finalPath n n) []) := card_rel e
    _ = Fintype.card (Outputs s n) := Fintype.card_congr (chainsEquiv _ n n)
    _ = Fintype.card (Label n) := (Fintype.card_congr (outputs s n)).symm
    _ = Fintype.card (GroupN n) := (card_rel (Young.fourier n)).symm
    _ = Fintype.card (GroupN ((grid s).rank j + (grid s).rest n j)) :=
      congrArg (fun u => Fintype.card (GroupN u)) (total_rank s hj).symm
    _ = Fintype.card ((grid s).Pending n j × GroupN ((grid s).rank j)) :=
      Fintype.card_congr (Young.Cut.pack _ _).symm
    _ = Fintype.card (Raw s n j) := by
      unfold Raw
      rw [Fintype.card_prod,Fintype.card_prod,card_rel (Young.fourier _)]

/-- Coordinates use the actual rank and rest presentations of j and n-j. -/
def coordinates (s : Orientation) (hj : j ≤ n) : State s n j ≃ Raw s n j :=
  Equiv.ofBijective (raw hj)
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨raw_injective hj,raw_card hj⟩)

theorem encoded_at (v : State s n j → ℂ) :
    encoded (signs s n) hj v (mask hj X) (word X) = v X := by
  rw [encoded,Finset.sum_apply,Finset.sum_apply,Fintype.sum_eq_single X]
  · simp [encodeSeam,wave_at,mask_at]
  · intro y ne
    erw [Pi.smul_apply,Pi.smul_apply,smul_eq_mul,encoded_delta y hj (raw hj X),
      if_neg (fun e => ne ((raw_injective hj) e).symm),mul_zero]

theorem encoded_coordinates (v : State s n j → ℂ)
    (a : (grid s).Pending n j) (l : Label ((grid s).rank j)) :
    encoded (signs s n) hj v a l = v ((coordinates s hj).symm (a,l)) := by
  obtain ⟨x,e⟩ := (coordinates s hj).surjective (a,l)
  have he := (coordinates s hj).symm_apply_apply x
  rw [e] at he
  rw [he,← show mask hj x = a from congrArg Prod.fst e,
    ← show word x = l from congrArg Prod.snd e]
  exact encoded_at x hj v

end Fourier.RectangleSchedule.UnitGrid
