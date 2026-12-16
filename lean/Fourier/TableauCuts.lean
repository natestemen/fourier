import Fourier.SignedInduction
import Fourier.StripSuffix

/-!
# Tableau prefixes at arbitrary cuts

Restrict both the old and the emitted tableau without presuming that
the diagrams between them carry a signed strip. Successive restrictions
are the one-box inclusions used by the branching formula.
-/

noncomputable section
namespace Fourier.Young.SignedInduction
open Contents StripSeed PieriDetour

abbrev Path (k : ℕ) := Σ A : Shape k, Tableau A

variable {n k : ℕ} {μ : Shape n} (U : Tableau μ)

private theorem exists_path (hk : k ≤ n) :
    ∃ P : Path k, Extends P.2 U := by
  induction n generalizing k with
  | zero =>
    obtain rfl : k = 0 := by omega
    exact ⟨⟨μ,U⟩,fun _ _ h => congrArg U.box (Fin.ext h)⟩
  | succ n ih =>
    rcases hk.eq_or_lt with eq | lt
    · subst k
      exact ⟨⟨μ,U⟩,fun _ _ h => congrArg U.box (Fin.ext h)⟩
    obtain ⟨ν,S,_,hs⟩ := U.restrictLast
    obtain ⟨P,hP⟩ := ih S (show k ≤ n by omega)
    refine ⟨P,fun i j he => ?_⟩
    let a : Fin n := ⟨i.val,by omega⟩
    rw [show i = a.castSucc from Fin.ext rfl,hs]
    exact hP _ _ he

def take (hk : k ≤ n) : Path k := (exists_path U hk).choose

theorem take_extends (hk : k ≤ n) : Extends (take U hk).2 U :=
  (exists_path U hk).choose_spec

theorem take_initial (hk : k ≤ n) : U.initial k = ((take U hk).1.val : Set Cell) := by
  ext c
  change (∃ i, i.val < k ∧ U.box i = c) ↔ c ∈ (take U hk).1.val
  rw [(take U hk).2.mem_iff]
  constructor
  · rintro ⟨i,hi,rfl⟩
    exact ⟨⟨i.val,hi⟩,(take_extends U hk i _ rfl).symm⟩
  · rintro ⟨j,rfl⟩
    exact ⟨⟨j.val,by omega⟩,j.isLt,take_extends U hk _ j rfl⟩

theorem take_eq (hk : k ≤ n) {κ : Shape k} (T : Tableau κ) (ht : Extends T U) :
    take U hk = ⟨κ,T⟩ := by
  have h := take_extends U hk
  generalize take U hk = P at h ⊢
  rcases P with ⟨A,V⟩
  have he (j : Fin k) : V.box j = T.box j :=
    (h ⟨j.val,by omega⟩ j rfl).symm.trans (ht _ j rfl)
  have eq : A = κ := by
    apply Subtype.ext
    apply YoungDiagram.ext
    ext c
    change c ∈ A.val ↔ c ∈ κ.val
    rw [V.mem_iff, T.mem_iff]
    simp only [he]
  subst A
  rw [Tableau.ext he]

theorem take_full : take U (le_refl n) = ⟨μ,U⟩ :=
  take_eq _ _ _ fun _ _ he => congrArg U.box (Fin.ext he)

theorem take_adds (hk : k+1 ≤ n) :
    Adds (take U (show k ≤ n by omega)).1.val (take U hk).1.val (U.box ⟨k,hk⟩) := by
  let i : Fin n := ⟨k,hk⟩
  have hf := U.fresh i
  have he := U.insert_step i
  change U.box i ∉ U.initial k at hf
  change U.initial (k+1) = insert (U.box i) (U.initial k) at he
  rw [take_initial U hk, take_initial U (show k ≤ n by omega)] at he
  rw [take_initial U (show k ≤ n by omega)] at hf
  refine ⟨hf,?_⟩
  apply Finset.coe_injective
  rw [Finset.coe_insert]
  exact he

theorem take_next (hk : k+1 ≤ n) :
    (take U hk).2 = addLast (take_adds U hk).le (take U (show k ≤ n by omega)).2 := by
  apply Tableau.ext_prefix
  intro i
  rw [addLast_box]
  exact (take_extends U hk ⟨i.val,by omega⟩ i.castSucc rfl).symm.trans
    (take_extends U _ _ i rfl)

end Fourier.Young.SignedInduction
