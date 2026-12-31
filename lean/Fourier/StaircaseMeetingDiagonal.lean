import Fourier.StaircaseMeetingPayload

/-!
# Inverting the content word by run numbers

Each diagonal of an ordinary tableau appears in northwest to southeast
order. Its earlier entries exhaust the diagonal above the current box.
This identifies both coordinates using the rank within equal keys and
a subtraction from the public content offset.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
open CliffordT RectangleSchedule.UnitGrid.Chunks Contents Strip Young.StripSeed
open Exchange.OpenRun.Padding.Active

variable {m b d h : ℕ} {κ : Shape m} (T : Tableau κ) (i : Fin m)

/-- Number of preceding records with the same key, with ties in input order. -/
def rank (key : Fin h → ℕ) (i : Fin h) :=
  (Finset.univ.filter fun j => j < i ∧ key j = key i).card

theorem diagonal :
    (Finset.univ.filter fun j => j < i ∧ T.content j = T.content i).card =
      min (T.box i).1 (T.box i).2 := by
  let C := Finset.univ.filter fun j => j < i ∧ T.content j = T.content i
  let f := fun j => min (T.box j).1 (T.box j).2
  have key (j : Fin m) (hj : j ∈ C) : T.content j = T.content i := (Finset.mem_filter.mp hj).2.2
  have eq : C.image f = Finset.range (f i) := by
    ext t
    rw [Finset.mem_range,Finset.mem_image]
    constructor
    · rintro ⟨j,h,rfl⟩
      have lt := (Finset.mem_filter.mp h).2.1
      have e := key j h
      have ne : ¬ T.box i ≤ T.box j := by
        intro q
        rcases q.eq_or_lt with u|u
        · exact lt.ne (T.box_injective u.symm)
        exact (not_lt.mpr lt.le) (T.property i j u)
      simp only [f,Tableau.content,Prod.le_def] at e ne ⊢
      omega
    · intro ht
      let k := f i-t
      let c := ((T.box i).1-k,(T.box i).2-k)
      have lt : c < T.box i := by
        unfold c k
        unfold f at *
        rw [lt_iff_le_not_ge,Prod.le_def,Prod.le_def]
        omega
      obtain ⟨j,below,rfl'⟩ := T.earlier i lt
      refine ⟨j,Finset.mem_filter.mpr ⟨Finset.mem_univ _,below,?_⟩,?_⟩ <;>
        simp only [Tableau.content,f,rfl',c,k] at * <;> omega
  have inj : Set.InjOn f C := by
    intro j e l g same
    have a := key j e
    have a' := key l g
    apply T.box_injective
    apply Prod.ext <;> simp only [Tableau.content,f] at a a' same <;> omega
  exact (Finset.card_image_of_injOn inj).symm.trans ((congrArg Finset.card eq).trans (Finset.card_range _))

def keys (s : Orientation) (b d : ℕ) (T : Tableau κ) (j : Fin (2*b)) : ℕ :=
  if h : j.val < m then Word.letter s b T ⟨j.val,h⟩ + 2^d else 0

theorem rank_keys (s : Orientation) (le : m ≤ b) :
    rank (keys s b d T) (i.castLE (show m ≤ 2*b by omega)) = min (T.box i).1 (T.box i).2 := by
  rw [← diagonal T i,rank]
  let fit : m ≤ 2*b := by omega
  symm
  refine Finset.card_bij (fun j _ => j.castLE fit) ?_ ?_ ?_
  · intro j hj
    obtain ⟨_,lt,e⟩ := Finset.mem_filter.mp hj
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _,lt,?_⟩
    simp only [keys,Fin.val_castLE,dif_pos j.isLt,dif_pos i.isLt,Nat.add_right_cancel_iff]
    change Word.letter s b T j = Word.letter s b T i
    cases s <;> simp only [Word.letter,code,Tableau.content] at e ⊢ <;> omega
  · exact fun _ _ _ _ e => Fin.ext (congrArg (@Fin.val (2*b)) e)
  · intro j hj
    obtain ⟨_,lt,e⟩ := Finset.mem_filter.mp hj
    have h : j.val < m := (show j.val < i.val from lt).trans i.isLt
    let a : Fin m := ⟨j.val,h⟩
    refine ⟨a,Finset.mem_filter.mpr ⟨Finset.mem_univ _,lt,?_⟩,rfl⟩
    simp only [keys,Fin.val_castLE,dif_pos h,dif_pos i.isLt,Nat.add_right_cancel_iff] at e
    have f := (Word.letter_bound (s := s) le T a).1
    have g := (Word.letter_bound (s := s) le T i).1
    have eq : Word.letter s b T a = Word.letter s b T i := e
    cases s <;> simp only [Tableau.content,code] at f g ⊢ <;> omega

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
