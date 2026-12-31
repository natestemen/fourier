import Fourier.StaircaseMeetingRelist

/-!
# Reversible Boolean changes between two disjoint sets of addresses

This constructor uses only the actual occupied addresses. In
particular the padded suffix of a processor is not copied into the
Boolean history.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Assign
open CliffordT Exchange.OpenRun.Padding

variable {α : Type} {m n k N : ℕ} {x : α → Bits m} {y : α → Bits n}

def Apart (f : Fin m ↪ Fin N) (g : Fin n ↪ Fin N) := ∀ i j, f i ≠ g j

theorem Apart.symm {f : Fin m ↪ Fin N} {g : Fin n ↪ Fin N} (e : Apart f g) : Apart g f :=
  fun j i h => e i j h.symm

def lift (f : Fin m ↪ Fin N) (x : Bits m) := fill f (blank N) x

theorem at_lift (f : Fin m ↪ Fin N) (x : Bits m) : lift f x ∘ f = x :=
  funext (fill_apply f (blank N) x)

theorem off_lift (f : Fin m ↪ Fin N) (x : Bits m) (i : Fin N)
    (miss : i ∉ Set.range f) : lift f x i = false :=
  fill_outside _ _ _ _ miss

theorem unique (f : Fin m ↪ Fin N) {x : Bits m} {X : Bits N} (hit : ∀ i, X (f i) = x i)
    (off : ∀ j, j ∉ Set.range f → X j = false) : lift f x = X := by
  funext j
  by_cases h : j ∈ Set.range f
  · obtain ⟨i,rfl⟩ := h
    exact (fill_apply _ _ _ _).trans (hit i).symm
  exact (off_lift _ _ _ h).trans (off j h).symm

variable {f : Fin m ↪ Fin N} {g : Fin n ↪ Fin N} {s : Fin k ↪ Fin N}
    (sep : Apart f g) (first : Apart f s) (last : Apart g s)

def sub {s : Fin k ↪ Fin N} (v : ℕ) (h : v ≤ k) := (Source.wires h).trans s

def writer (J : Boolean.Job m n) (h : J.size ≤ k) : Writer g where
  count := m
  job := J
  wires := join (join f (sub (s := s) J.size h) (fun i j => first i _)) g
    (fun i j => by
      cases i using Fin.addCases <;> simp only [join,Fin.addCases_left,Fin.addCases_right,
        Function.Embedding.coeFn_mk]
      · exact sep _ _
      · exact last.symm _ _)
  fixed _ := by simp [join]

theorem data_at (J : Boolean.Job m n) (h : J.size ≤ k) (i : Fin m) :
    (writer sep first last J h).wires ((i.castAdd J.size).castAdd n) = f i := by
  change (join (join f (sub (s := s) J.size h) (fun i j => first i _)) g
    (by intro i j;cases i using Fin.addCases <;> simp [join] <;> first | exact sep _ _ | exact last.symm _ _)) _ = _
  simp [join]

theorem scratch_at (J : Boolean.Job m n) (h : J.size ≤ k) (i : Fin J.size) :
    (writer sep first last J h).wires ((Fin.natAdd m i).castAdd n) = sub (s := s) J.size h i := by
  change (join (join f (sub (s := s) J.size h) (fun i j => first i _)) g
    (by intro i j;cases i using Fin.addCases <;> simp [join] <;> first | exact sep _ _ | exact last.symm _ _)) _ = _
  simp [join]

theorem write_at (J : Boolean.Job m n) (h : J.size ≤ k)
    (x : Bits m) (y : Bits n) (e : Port.Join.answer J x = y) :
    (writer sep first last J h).From (lift f x) (fill g (lift f x) y) := by
  let A := writer sep first last J h
  have read : A.data (lift f x) = x := by
    funext i
    change lift f x (A.wires (((i : Fin m).castAdd J.size).castAdd n)) = x i
    exact (congrArg _ (data_at sep first last J h i)).trans (fill_apply f (blank N) x i)
  refine ⟨⟨?_,?_⟩,?_,?_⟩
  · intro i
    apply off_lift
    rintro ⟨j,hj⟩
    change f j = (writer sep first last J h).wires ((Fin.natAdd m (i : Fin J.size)).castAdd n) at hj
    exact first j _ (hj.trans (scratch_at sep first last J h i))
  · have get : fill g (lift f x) y ∘ g = y := funext (fill_apply _ _ _)
    change Port.Join.answer J (A.data _) = _
    rw [read,get,e]
  · exact funext (fun j => off_lift f x _ (fun ⟨i,hi⟩ => sep i j hi))
  · exact fun i miss => (fill_outside _ _ _ _ miss).symm

include sep in
theorem swap (x : Bits m) (y : Bits n) :
    fill g (lift f x) y = fill f (lift g y) x := by
  funext j
  by_cases h : j ∈ Set.range f
  · obtain ⟨i,rfl⟩ := h
    rw [fill_apply,fill_outside _ _ _ _ (fun ⟨l,e⟩ => sep i l e.symm),lift,fill_apply]
  rw [fill_outside f _ _ _ h]
  by_cases l : j ∈ Set.range g
  · obtain ⟨i,rfl⟩ := l
    rw [fill_apply,lift,fill_apply]
  rw [fill_outside _ _ _ _ l,off_lift _ _ _ h,off_lift _ _ _ l]

include sep first last in
theorem update {p q : ℕ} (P : p ≤ k) (Q : q ≤ k) (A : CanWrite p 1 x y)
    (B : CanWrite q 1 y x) :
    ∃ U : Update N, U.cost ≤ 30*(p+q)+m+n ∧ ∀ z, U.Maps (lift f (x z)) (lift g (y z)) := by
  obtain ⟨J,cj,aj⟩ := A
  obtain ⟨H,ch,ah⟩ := B
  rw [one_mul] at cj ch
  let D := writer sep first last J (cj.trans P)
  let C := writer sep.symm last first H (ch.trans Q)
  refine ⟨.seq (.write D) (.erase C),?_,fun z => ?_⟩
  · change 30*J.size+n+(30*H.size+m) ≤ _
    omega
  refine ⟨_,write_at sep first last J (cj.trans P) _ _ (aj z),?_⟩
  rw [swap sep]
  exact write_at sep.symm last first H (ch.trans Q) _ _ (ah z)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Assign
