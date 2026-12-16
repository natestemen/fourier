import Fourier.ReadingBand

/-!
# Signed run characters of the actual reading seeds

The adjacent matrix is diagonal on a seed when both labels belong
to a single line. Arbitrary within-run permutations give precisely
the desired character, including after a translated band is refilled.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Contents.Reading
open Strip Young Equiv
variable {n : ℕ} (s : Orientation) (A : Shape n) (i : ℕ)

theorem run_gap (a b : Fin (length s A.val i)) (h : a.val+1 = b.val) :
    Word.gap ((run s A i).slot a) ((run s A i).slot b) (eigen A (seed s A)) = s.phase := by
  unfold Word.gap eigen Tableau.content
  rw [run_box,run_box,← h]
  cases s <;> simp [cell,Orientation.phase]

theorem run_gen (a b : Fin (length s A.val i)) (h : a.val+1 = b.val) (Y : Tableau A) :
    generator A ((run s A i).slot a) ((run s A i).slot b) Y (seed s A) =
      if Y = seed s A then s.phase else 0 := by
  rw [← symmetric,Matrix.transpose_apply]
  have cmp : (seed s A).box ((run s A i).slot a) < (seed s A).box ((run s A i).slot b) := by
    rw [run_box,run_box]
    cases s <;> simp only [cell,lt_iff_le_not_ge,Prod.le_def] <;> omega
  have m := blocked ((run s A i).adj a b h) (seed s A) cmp
  have inv : (s.phase)⁻¹ = s.phase := by cases s <;> simp [Orientation.phase]
  rw [run_gap s A i a b h] at m
  simp only [generator,Matrix.of_apply,m,ite_self,add_zero,run_gap s A i a b h,inv,eq_comm]

theorem run_character (p : GroupN (length s A.val i)) (Y : Tableau A) :
    (representation n).rep A ((run s A i).embed p) Y (seed s A) =
      if Y = seed s A then s.character p else 0 := by
  induction p using PermLift.induction with
  | one =>
    rw [map_one,(representation _).one,Matrix.one_apply]
    cases s <;> simp [Orientation.character]
  | step p a b h ih =>
    have phase : s.character p * s.phase = s.character (p * swap a b) := by
      cases s
      · simp [Orientation.character,Orientation.phase,Perm.sign_swap (show a ≠ b by omega)]
      · simp [Orientation.character,Orientation.phase]
    rw [map_mul,Interval.embed_swap,(representation _).mul,representation_swap _ _ _
      ((run s A i).adj a b h),Matrix.mul_apply]
    simp only [run_gen s A i a b h,mul_ite,mul_zero,Finset.sum_ite_eq',
      Finset.mem_univ,↓reduceIte,ih,ite_mul,zero_mul,phase]

theorem filled_character {m : ℕ} {B : Shape m} (b : Band A B)
    (p : GroupN (length s A.val i)) (Y : Tableau B) :
    (representation m).rep B (b.embed ((run s A i).embed p)) Y (b.fill (seed s A)) =
      if Y = b.fill (seed s A) then s.character p else 0 := by
  by_cases h : Y ∈ Set.range b.fill
  · obtain ⟨U,rfl⟩ := h
    rw [b.entry,run_character,b.inj_fill.eq_iff]
  · rw [b.outside_zero _ _ _ h,if_neg (fun e => h ⟨_,e.symm⟩)]

variable (lo h : ℕ) (d : Orientation)

/-- The larger seed can be changed independently on this entire band. -/
def refilled := (band s lo h A).fill (seed d (localShape s lo h A))

theorem refilled_same : refilled s A lo h s = seed s A := restore s lo h A

theorem refilled_outside (j : Fin n) (e : j ∉ Set.range (slot s lo h A)) :
    (refilled s A lo h d).box j = (seed s A).box j :=
  outside s lo h A _ _ e

theorem refilled_run (a : Fin (length d (slice s lo h A.val) i)) :
    (refilled s A lo h d).box (slot s lo h A ((run d (localShape s lo h A) i).slot a)) =
      shift s lo (cell d i a.val) := by
  unfold refilled
  rw [inside,run_box]

theorem refilled_character (p : GroupN (length d (slice s lo h A.val) i)) (Y : Tableau A) :
    (representation n).rep A
      ((band s lo h A).embed ((run d (localShape s lo h A) i).embed p))
      Y (refilled s A lo h d) =
        if Y = refilled s A lo h d then d.character p else 0 :=
  filled_character d _ i (band s lo h A) p Y

end Fourier.Contents.Reading
