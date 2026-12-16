import Fourier.StripSuffix

/-!
# Legal strip orders as tableau extensions

An order of the signed contents is legal precisely when the boxes
form a standard suffix. The canonical vector evaluated at that
extension has the signed word coefficient used by the exterior minor.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv Triangular

variable {s : Orientation} {m n h : ℕ} {κ : Shape m} {ν : Shape n}

/-- Equality of sorted lists follows from one inclusion when they
have equal length and no repeated coordinates. -/
theorem sorted_of_inclusion {x y : Fin h → ℝ} (hx : StrictMono x) (hy : StrictMono y)
    (xy : ∀ j, x j ∈ Set.range y) : x = y := by
  choose f hf using xy
  have inj : Function.Injective f := fun i j e =>
    hx.injective ((hf i).symm.trans ((congrArg y e).trans (hf j)))
  have surj := (Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,rfl⟩
  funext i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    rcases lt_trichotomy (x i) (y i) with lt | eq | gt
    · have h := hy.lt_iff_lt.mp ((hf i).trans_lt lt)
      exact (h.ne (hx.injective ((ih _ h).trans (hf i)))).elim
    · exact eq
    · obtain ⟨j,he⟩ := surj.2 i
      have hj : x j = y i := (hf j).symm.trans (congrArg y he)
      have h := hx.lt_iff_lt.mp (hj.trans_lt gt)
      exact (h.ne (hy.injective ((ih _ h).symm.trans hj))).elim

section Ordered

variable (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
  (τ : Perm (Fin h)) (legal : Legal (v.labels (length_eq κ ν len) ∘ τ))

include legal in
private theorem realizes :
    ∃ U : Tableau ν, eigen ν U = (band m n h len.ge).word s
      (eigen ν (fill v len T)) (v.labels (length_eq κ ν len)) τ := by
  apply Interval.realize _ _ _ (v.separated _) Fin.revPerm (v.decreasing _) (fill v len T)
  · funext j
    by_cases hj : j ∈ Set.range (band m n h len.ge).slot
    · obtain ⟨i,rfl⟩ := hj
      rw [Interval.inside]
      exact fill_after v len T _ i rfl
    · exact (Function.extend_apply' _ _ j hj).symm
  · exact (root_pos _ legal).ne'

/-- Extend a fixed prefix tableau by the specified legal order. -/
def ordered := (realizes v len T τ legal).choose

theorem ordered_word :
    eigen ν (ordered v len T τ legal) = (band m n h len.ge).word s
      (eigen ν (fill v len T)) (v.labels (length_eq κ ν len)) τ :=
  (realizes v len T τ legal).choose_spec

theorem ordered_prefix (i : Fin n) (j : Fin m) (eq : i.val = j.val) :
    (ordered v len T τ legal).box i = T.box j := by
  refine prefix_boxes T _ ?_ i j eq
  intro a b hab
  have hn : a ∉ Set.range (band m n h len.ge).slot := by
    rintro ⟨r,hr⟩
    have : m + r.val = a.val := congrArg Fin.val hr
    omega
  exact (congrFun (ordered_word v len T τ legal) a).trans
    ((Function.extend_apply' _ _ _ hn).trans (fill_before v len T a b hab))

theorem ordered_box (i : Fin h) :
    (ordered v len T τ legal).box ((band m n h len.ge).slot i) =
      (v.order (length_eq κ ν len) (τ i)).val := by
  let U := ordered v len T τ legal
  let j := (band m n h len.ge).slot i
  have pre : Extends T U := ordered_prefix v len T τ legal
  have hmem := pre.skew_mem j (Nat.le_add_right m i.val)
  refine v.inj hmem (v.order _ (τ i)).property ?_
  apply Int.cast_injective (α := ℝ)
  apply s.physical_inj
  rw [physical]
  change eigen ν U ((band m n h len.ge).slot i) =
    s.physical (v.labels (length_eq κ ν len) (τ i))
  unfold U
  rw [ordered_word, Interval.inside]

theorem ordered_coeff :
    vector v len T (ordered v len T τ legal) =
      s.coeff (v.labels (length_eq κ ν len)) τ := by
  rw [vector, restrict, Function.comp_apply, ordered_word, Interval.on_word _ _ _ (v.separated _)]

end Ordered

/-- No phase or multiplicity ambiguity remains after fixing the order. -/
theorem ordered_injective (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
    {τ σ : Perm (Fin h)} {l : Legal (v.labels (length_eq κ ν len) ∘ τ)}
    {r : Legal (v.labels (length_eq κ ν len) ∘ σ)}
    (he : ordered v len T τ l = ordered v len T σ r) : τ = σ := by
  apply (band m n h len.ge).injective s (eigen ν (fill v len T)) (v.separated _)
  rw [← ordered_word v len T τ l, he, ordered_word]

theorem ordered_surjective (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
    (U : Tableau ν) (pre : Extends T U) :
    ∃ (τ : Perm (Fin h)) (l : Legal (v.labels (length_eq κ ν len) ∘ τ)),
      ordered v len T τ l = U := by
  obtain ⟨τ,l,boxes⟩ := extends_order v len T U pre
  refine ⟨τ,l,Tableau.ext ?_⟩
  intro i
  by_cases hi : i.val < m
  · exact (ordered_prefix v len T τ l i ⟨i.val,hi⟩ rfl).trans (pre i _ rfl).symm
  · let j : Fin h := ⟨i.val-m,by omega⟩
    have e : (band m n h len.ge).slot j = i := Fin.ext (Nat.add_sub_of_le (not_lt.mp hi))
    rw [← e, ordered_box, boxes]

/-- All and only legal orders occur among the standard extensions. -/
def orderEquiv (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ) :
    {τ : Perm (Fin h) // Legal (v.labels (length_eq κ ν len) ∘ τ)} ≃
      {U : Tableau ν // Extends T U} := by
  refine Equiv.ofBijective
    (fun τ => ⟨ordered v len T τ.val τ.property,ordered_prefix v len T τ.val τ.property⟩) ⟨?_,?_⟩
  · exact fun x y he => Subtype.ext (ordered_injective v len T
      (l := x.property) (r := y.property) (congrArg Subtype.val he))
  · intro U
    obtain ⟨τ,l,he⟩ := ordered_surjective v len T U.val U.property
    exact ⟨⟨τ,l⟩,Subtype.ext he⟩

end Fourier.Young.StripSeed
