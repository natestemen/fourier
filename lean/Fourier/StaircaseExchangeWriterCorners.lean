import Fourier.StaircaseExchangeRelabel

/-!
# Tests for paired Boolean writers on the original labels

When fields change length, their physical addresses may overlap.
Only the bits outside the old and new fields must coincide. A
vacated address must end clean and a newly occupied address must
start clean. No intermediate basis labels are required in the tests.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Writer
open CliffordT

variable {n d e : ℕ} {left : Fin d ↪ Fin n} {right : Fin e ↪ Fin n}
    (A : Writer left) (B : Writer right) {x y : Bits n}

theorem result_of_off {o : Bits d} (off : SameOutside left x y) (h : A.Result x o) :
    A.Result y o := by
  have pair (i : Fin (A.count+A.job.size)) :
      x (A.wires (i.castAdd d)) = y (A.wires (i.castAdd d)) := by
    apply off
    rintro ⟨j,eq⟩
    rw [← A.fixed] at eq
    have v := congrArg Fin.val (A.wires.injective eq)
    simp only [Fin.val_castAdd, Fin.val_natAdd] at v
    omega
  have data : A.data y = A.data x := funext fun j => (pair (j.castAdd _)).symm
  refine ⟨fun i => (pair (Fin.natAdd _ i)).symm.trans (h.1 i),?_⟩
  rw [data,h.2]

theorem from_fill {o : Bits d} (empty : x ∘ left = fun _ => false) (job : A.Result x o) :
    A.From x (CliffordT.fill left x o) := by
  have eq : CliffordT.fill left x o ∘ left = o := funext (fill_apply left x o)
  refine ⟨?_,empty,fun j h => (fill_outside left x o j h).symm⟩
  rwa [eq]

theorem from_blank (job : A.Result x (x ∘ left)) :
    A.From (CliffordT.fill left x (fun _ => false)) x := by
  have off : SameOutside left (CliffordT.fill left x (fun _ => false)) x :=
    fill_outside left x _
  exact ⟨A.result_of_off (fun i g => (off i g).symm) job,
    funext (fill_apply left x _),off⟩

structure Vacancy (left : Fin d ↪ Fin n) (right : Fin e ↪ Fin n) (x y : Bits n) : Prop where
  vacant : ∀ i, (¬∃ j, left j = right i) → x (right i) = false
  clear : ∀ i, (¬∃ j, right j = left i) → y (left i) = false
  stable : ∀ i, (¬∃ j, left j = i) → (¬∃ j, right j = i) → x i = y i

theorem Vacancy.blank (v : Vacancy left right x y) :
    CliffordT.fill left x (fun _ => false) = CliffordT.fill right y (fun _ => false) := by
  funext i
  by_cases l : ∃ j, left j = i
  · obtain ⟨j,rfl⟩ := l
    rw [fill_apply]
    by_cases r : ∃ k, right k = left j
    · obtain ⟨k,h⟩ := r
      rw [← h,fill_apply]
    · rw [fill_outside _ _ _ _ r,v.clear j r]
  · rw [fill_outside _ _ _ _ l]
    by_cases r : ∃ k, right k = i
    · obtain ⟨k,rfl⟩ := r
      rw [fill_apply,v.vacant k l]
    · rw [fill_outside _ _ _ _ r,v.stable i l r]

theorem common (v : Vacancy left right x y) (a : A.Result x (x ∘ left))
    (b : B.Result y (y ∘ right)) : ∃ u, A.From u x ∧ B.From u y :=
  ⟨_,A.from_blank a,by rw [v.blank]; exact B.from_blank b⟩

theorem together (apart : ∀ i j, left i ≠ right j) (v : Vacancy left right x y)
    (a : A.Result y (x ∘ left)) (b : B.Result x (y ∘ right)) :
    ∃ u, B.From x u ∧ A.From y u := by
  have eq : CliffordT.fill right x (y ∘ right) = CliffordT.fill left y (x ∘ left) := by
    funext i
    by_cases l : ∃ j, left j = i
    · obtain ⟨j,rfl⟩ := l
      rw [fill_outside _ _ _ _ (by rintro ⟨i,h⟩; exact apart j i h.symm),fill_apply]
      rfl
    · rw [fill_outside _ _ _ _ l]
      by_cases r : ∃ k, right k = i
      · obtain ⟨k,rfl⟩ := r
        rw [fill_apply]
        rfl
      · rw [fill_outside _ _ _ _ r,v.stable i l r]
  have left0 : y ∘ left = fun _ => false := funext fun i =>
    v.clear i (fun ⟨j,h⟩ => apart i j h.symm)
  have right0 : x ∘ right = fun _ => false := funext fun j =>
    v.vacant j (fun ⟨i,h⟩ => apart i j h)
  exact ⟨_,B.from_fill right0 b,by rw [eq]; exact A.from_fill left0 a⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Writer
