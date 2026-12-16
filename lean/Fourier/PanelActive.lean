import Fourier.PanelAlignment

/-!
# Active ranks and pending phases without old-slot lookups

For a contiguous list of runs the active start is recovered by
subtracting the live suffix length from the full active rank.
The pending prefix records are spectators. Only the hit columns of
the actual runs are used in the parity or the three active cuts.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Finset

variable {N r n k : ℕ} {ι : Type}

namespace Series
variable (X : Series N r) (Z : Plan r)

theorem in_run (i : Fin r) (t : Fin N) :
    t ∈ run X.labels (i.natAdd (X.cut 0)) ↔
      X.cut i.val ≤ t.val ∧ t.val < X.cut (i.val+1) := by
  have a := X.threshold i.val i.isLt.le t
  have b := X.threshold (i.val+1) i.isLt t
  rw [mem_run,Fin.ext_iff,Fin.val_natAdd]
  omega

theorem run_size (i : Fin r) :
    (run X.labels (i.natAdd (X.cut 0))).card = X.amount i.val := by
  have eq : (run X.labels (i.natAdd (X.cut 0))) = univ.image (X.interval i).slot := by
    ext t
    rw [in_run,mem_image]
    constructor
    · rintro ⟨lo,hi⟩
      obtain ⟨j,e⟩ := X.contains i t lo hi
      exact ⟨j,mem_univ _,e⟩
    · rintro ⟨j,_,rfl⟩
      exact X.bounds i j
  rw [eq,card_image_of_injective _ (X.interval i).inj,card_univ,Fintype.card_fin]

theorem first_cols : (X.columns Z).X = Z.X.image (Fin.natAdd (X.cut 0)) := by
  ext t
  cases t using Fin.addCases with
  | left i =>
    simp only [columns,Plan.X,segment,mem_filter,mem_univ,true_and,Fin.val_castAdd,mem_image,
      Fin.ext_iff,Fin.val_natAdd]
    exact iff_of_false (by omega) (by rintro ⟨j,_,e⟩; omega)
  | right j =>
    rw [(Fin.natAdd_injective r (X.cut 0)).mem_finset_image]
    simp only [columns,Plan.X,segment,mem_filter,mem_univ,true_and,Fin.val_natAdd]
    omega

theorem second_cols : (X.columns Z).Y = Z.Y.image (Fin.natAdd (X.cut 0)) := by
  ext t
  cases t using Fin.addCases with
  | left i =>
    simp only [columns,Plan.Y,segment,mem_filter,mem_univ,true_and,Fin.val_castAdd,mem_image,
      Fin.ext_iff,Fin.val_natAdd]
    exact iff_of_false (by omega) (by rintro ⟨j,_,e⟩; omega)
  | right j =>
    rw [(Fin.natAdd_injective r (X.cut 0)).mem_finset_image]
    simp only [columns,Plan.Y,segment,mem_filter,mem_univ,true_and,Fin.val_natAdd]
    omega

theorem remaining_cols :
    (X.columns Z).initialᶜ = Z.initialᶜ.image (Fin.natAdd (X.cut 0)) := by
  ext t
  cases t using Fin.addCases with
  | left i =>
    simp only [columns,Plan.initial,segment,mem_filter,mem_univ,true_and,Fin.val_castAdd,mem_image,
      Fin.ext_iff,Fin.val_natAdd,mem_compl]
    exact iff_of_false (by omega) (by rintro ⟨j,_,e⟩; omega)
  | right j =>
    rw [(Fin.natAdd_injective r (X.cut 0)).mem_finset_image]
    simp only [columns,Plan.initial,segment,mem_filter,mem_univ,true_and,Fin.val_natAdd,mem_compl]
    omega

theorem old_fixed (i : Fin (X.cut 0)) : (X.columns Z).perm (i.castAdd r) = i.castAdd r := by
  apply Fin.ext
  rw [Plan.at_slot,if_pos]
  change i.val < X.cut 0 + Z.a
  omega

end Series

namespace Colors
variable (F : Colors n k ι) {L : Fin (n+k) → Fin N} [Fintype ι]

theorem actual_total (T : F.Record L) : F.actual T univ = n := by
  let a := F.chooseMask L T
  have eq : F.record L a = T := F.choose_record L T
  have h := F.actual_mass (L := L) a (J := univ) (U := univ) (fun _ => by simp)
  rw [eq] at h
  simpa only [mass,mem_univ,ite_true,sum_const,card_univ,Fintype.card_fin,
    smul_eq_mul,mul_one] using h

theorem actual_complement (T : F.Record L) (U : Finset (Fin N)) :
    F.actual T U = n - F.actual T Uᶜ := by
  have eq := F.actual_total T
  unfold actual at *
  rw [← sum_add_sum_compl U] at eq
  omega

variable (X : Series (n+k) r) (Z : Plan r) (T : F.Record X.labels)

def column (i : Fin r) := T.val (i.natAdd (X.cut 0))

def remaining (J : Finset (Fin r)) :=
  ∑ i ∈ J, (X.amount i.val - ∑ l, F.column X T i l)

theorem shifted_actual (J : Finset (Fin r)) :
    F.actual T (J.image (Fin.natAdd (X.cut 0))) = F.remaining X T J := by
  rw [actual,sum_image (Fin.natAdd_injective r (X.cut 0)).injOn]
  simp only [remaining,column,X.run_size]

theorem panel_parity :
    F.parity (X.alignment Z).bands T =
      ∑ l, (∑ i ∈ Z.X, F.column X T i l) * ∑ j ∈ Z.Y, F.column X T j l := by
  change (∑ i, F.rowTotal T (X.columns Z).X i * F.rowTotal T (X.columns Z).Y i) = _
  rw [X.first_cols,X.second_cols]
  simp only [rowTotal,column,sum_image (Fin.natAdd_injective r (X.cut 0)).injOn]

theorem panel_cuts :
    let A := F.activePlan (X.alignment Z).bands T
    A.a = n - F.remaining X T Z.initialᶜ ∧
    A.b = A.a + F.remaining X T Z.X ∧
    A.c = A.b + F.remaining X T Z.Y := by
  have s : F.actual T (X.columns Z).initial = n - F.remaining X T Z.initialᶜ := by
    rw [F.actual_complement,X.remaining_cols,shifted_actual]
  have x : F.actual T (X.columns Z).X = F.remaining X T Z.X := by rw [X.first_cols,shifted_actual]
  have y : F.actual T (X.columns Z).Y = F.remaining X T Z.Y := by rw [X.second_cols,shifted_actual]
  exact ⟨s,congrArg (_ + ·) x,congrArg (_ + ·) y⟩

end Colors
end Fourier.Young.Cut.Panel
