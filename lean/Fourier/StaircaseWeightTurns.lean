import Fourier.StaircaseWeightBands
import Fourier.CarrierRelease
import Fourier.CarrierYoung

/-!
# A whole batch of ranked index changes on a carrier

Apply the actual extraction, exchange two local seed names, and unextract.
The interval action is fixed by its original position, independently of the
current filling and of the rank at which the band is reached.  The ambient
copy may be embedded in any representation intertwining its Young action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading Strip Carrier.Circuit Young

variable {n w : ℕ} {X : Type} (A : Shape n) (d e : ℕ → Orientation)
    (D : Action n X) (J : Tableau A → X → ℂ)

/-- In the local Fourier coordinates exchange only the last tableau. -/
def exchangeSeeds (a b : Orientation) (m : ℕ) : Reindex m Unit :=
  fun μ => Equiv.swap ((),seed a μ) ((),seed b μ)

/-- The group acts on the original contiguous interval of labels. -/
def intervalAction (j : ℕ) : Action (area A j) X :=
  fun g => D ((band .horizontal (first j) (width j) A).embed g)

def turn (j : ℕ) : (Unit → X → ℂ) →ₗ[ℂ] (Unit → X → ℂ) :=
  Carrier.Circuit.shift (intervalAction A D j) (exchangeSeeds (d j) (e j) (area A j))

def sweep (js : List ℕ) (v : Unit → X → ℂ) :=
  js.foldl (fun u j => turn A d e D j u) v

theorem same_action (j : ℕ) (B : Band (diagram A j) A)
    (slot : B.slot = place A j) :
    intervalAction A D j = fun g => D (B.embed g) := by
  let C := band .horizontal (first j) (width j) A
  have eq : C.slot = B.slot := slot.symm
  funext g
  change D (C.embed g) = D (B.embed g)
  apply congrArg D
  apply Equiv.ext
  intro k
  by_cases mem : k ∈ Set.range C.slot
  · obtain ⟨i,rfl⟩ := mem
    rw [C.embed_on, eq, B.embed_on]
  · rw [C.embed_off _ _ mem, B.embed_off _ _ (by rwa [← eq])]

private theorem one_turn (h : Intertwines D J) (j : ℕ) (B : Band (diagram A j) A)
    (slot : B.slot = place A j) :
    turn A d e D j (put () (J (B.fill (seed (d j) (diagram A j))))) =
      put () (J (B.fill (seed (e j) (diagram A j)))) := by
  have sub : Intertwines (intervalAction A D j) (J ∘ B.fill) := by
    rw [same_action A D j B slot]
    exact restrict_band B h
  have eq := shift_copy _ (exchangeSeeds (d j) (e j) (area A j)) sub ()
    (seed (d j) (diagram A j))
  have swap {m : ℕ} (μ : Shape m) (a b : Orientation) :
      exchangeSeeds a b m μ ((),seed a μ) = ((),seed b μ) := Equiv.swap_apply_left _ _
  erw [swap] at eq
  exact eq

/-- Only the bands still on the work list retain their old orientation. -/
private def Ready (w : ℕ) (js : List ℕ) (U : Tableau A) : Prop :=
  ∀ j < ranks w, ∀ i, U.box (place A j i) =
    raise j ((seed (if j ∈ js then d j else e j) (diagram A j)).box i)

private theorem ready_step {j : ℕ} {js : List ℕ} {U : Tableau A}
    (ready : Ready A d e w (j::js) U) (hj : j < ranks w) (fresh : j ∉ js) :
    ∃ B : Band (diagram A j) A, B.slot = place A j ∧
      B.fill (seed (d j) (diagram A j)) = U ∧
      Ready A d e w js (B.fill (seed (e j) (diagram A j))) := by
  have ref : ∀ i, U.box (place A j i) =
      Band.translate (first j) 0 ((seed (d j) (diagram A j)).box i) := by
    intro i
    simpa only [if_pos List.mem_cons_self] using ready j hj i
  let cover := Band.covers_of_reference U (first j) 0 _ ref
  let B : Band (diagram A j) A := Band.ofTranslate U (first j) 0 (offset := offset .horizontal
    A.val (first j)) (slot := place A j) (fun _ => rfl) cover
  refine ⟨B,rfl,Band.ofTranslate_reference _ _ _ _ _ _ ref,?_⟩
  intro k hk i
  by_cases eq : k = j
  · subst k
    rw [if_neg fresh]
    exact Band.ofTranslate_inside _ _ _ _ _ _ _
  have outside : place A k i ∉ Set.range (place A j) := by
    rintro ⟨l,el⟩
    rcases lt_or_gt_of_ne eq with lt|lt
    · exact (earlier_band A lt i l).ne el.symm
    · exact (earlier_band A lt l i).ne el
  have old := ready k hk i
  simp only [List.mem_cons,eq,false_or] at old
  exact (Band.ofTranslate_outside _ _ _ _ _ _ _ outside).trans old

private theorem sweep_ready (fit : n ≤ w) (h : Intertwines D J) (js : List ℕ)
    (present : ∀ j ∈ js, j < ranks w) (once : js.Nodup) (U : Tableau A)
    (ready : Ready A d e w js U) :
    sweep A d e D js (put () (J U)) = put () (J (chunk A e (ranks w))) := by
  induction js generalizing U with
  | nil =>
    have eq : U = chunk A e (ranks w) := by
      apply Tableau.ext
      intro i
      obtain ⟨j,hj,k,rfl⟩ := locate A fit i
      rw [chunk_box A e j hj]
      simpa using ready j hj k
    rw [eq]
    rfl
  | cons j js ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp once
    obtain ⟨B,pos,old,next⟩ := ready_step A d e ready (present j List.mem_cons_self) fresh
    rw [sweep,List.foldl_cons,← old,one_turn A d e D J h j B pos]
    exact ih (fun k hk => present k (List.mem_cons_of_mem _ hk)) tail _ next

/-- Exact ideal action of the batch on any embedded copy.  No representation
indices are physically permuted into rank order. -/
theorem ranked_change (fit : n ≤ w) (h : Intertwines D J) :
    sweep A d e D (ranked A w) (put () (J (chunk A d (ranks w)))) =
      put () (J (chunk A e (ranks w))) := by
  apply sweep_ready A d e D J fit h _ (fun j hj => (ranked_mem A w j).mp hj)
    (ranked_nodup A w)
  intro j hj i
  rw [if_pos ((ranked_mem A w j).mpr hj)]
  exact chunk_box A d j hj i

end Fourier.Staircase.Bands
