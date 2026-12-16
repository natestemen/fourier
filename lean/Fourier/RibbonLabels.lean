import Fourier.RibbonChoices

/-!
# Exterior labels of the two orders of a mixed ribbon

Both midpoint alphabets use the same component index set and degree.
These bijections recover the exact selected low and high endpoint
rows, including all mandatory coordinates and the zero degree case.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Contents YoungDiagram Exterior

section Free

variable {I : Type} [Fintype I] {A F : Finset ℕ} {h v : ℕ}
  (u : I ≃ ↥(A \ F)) (bound : F ⊆ A) (degree : h = F.card+v)

private def freeRows (P : Choices A F h) := Finset.univ.filter (fun i => (u i).val ∈ P.val)

private theorem decode_free (P : Choices A F h) :
    (freeRows u P).image (fun i => (u i).val) = P.val \ F := by
  ext r
  rw [Finset.mem_image,Finset.mem_sdiff]
  constructor
  · rintro ⟨i,hi,rfl⟩
    exact ⟨(Finset.mem_filter.mp hi).2,(Finset.mem_sdiff.mp (u i).property).2⟩
  · rintro ⟨mem,no⟩
    obtain ⟨i,hi⟩ := u.surjective ⟨r,Finset.mem_sdiff.mpr ⟨P.property.1 mem,no⟩⟩
    exact ⟨i,Finset.mem_filter.mpr ⟨Finset.mem_univ _,by rw [hi]; exact mem⟩,
      congrArg Subtype.val hi⟩

omit [Fintype I] in
private theorem inj : Function.Injective (fun i => (u i).val) :=
  fun _ _ e => u.injective (Subtype.ext e)

include degree in
private theorem size_free (P : Choices A F h) : (freeRows u P).card = v := by
  rw [← Finset.card_image_of_injective _ (inj u),decode_free,
    Finset.card_sdiff_of_subset P.property.2.1,P.property.2.2,degree,Nat.add_sub_cancel_left]

include bound degree in
private theorem realize_free (Q : Basis I v) : ∃ P : Choices A F h, freeRows u P = Q.val := by
  let G := Q.val.image (fun i => (u i).val)
  have dis : Disjoint F G := by
    apply Finset.disjoint_left.mpr
    intro r hr hg
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hg
    exact (Finset.mem_sdiff.mp (u i).property).2 hr
  have sub : G ⊆ A := by
    intro r hr
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hr
    exact (Finset.mem_sdiff.mp (u i).property).1
  have sz : (F ∪ G).card = h := by
    rw [Finset.card_union_of_disjoint dis,Finset.card_image_of_injective _ (inj u),Q.property,degree]
  refine ⟨⟨F ∪ G,Finset.union_subset bound sub,Finset.subset_union_left,sz⟩,?_⟩
  ext i
  have no := (Finset.mem_sdiff.mp (u i).property).2
  simp only [freeRows,Finset.mem_filter,Finset.mem_univ,true_and,Finset.mem_union,
    no,false_or,G]
  constructor
  · intro mem
    obtain ⟨j,hj,hji⟩ := Finset.mem_image.mp mem
    exact (inj u hji) ▸ hj
  · exact fun mem => Finset.mem_image_of_mem _ mem

def freeEquiv : Choices A F h ≃ Basis I v := by
  refine Equiv.ofBijective (fun P => ⟨freeRows u P,size_free u degree P⟩) ⟨?_,?_⟩
  · intro P Q e
    have he : freeRows u P = freeRows u Q := congrArg Subtype.val e
    have hd := decode_free u P
    rw [he,decode_free] at hd
    apply Subtype.ext
    exact (Finset.sdiff_union_of_subset P.property.2.1).symm.trans
      ((congrArg (· ∪ F) hd.symm).trans (Finset.sdiff_union_of_subset Q.property.2.1))
  · intro Q
    obtain ⟨P,he⟩ := realize_free u bound degree Q
    exact ⟨P,Subtype.ext he⟩

theorem free_rows (P : Choices A F h) :
    (freeEquiv u bound degree P).val.image (fun i => (u i).val) = P.val \ F :=
  decode_free u P

end Free

variable {m h k : ℕ} {K : Shape m} {B : Shape (m+k+h)} (thin : Thin K.val B.val)

def inputRows (R : Source .horizontal K B) :
    Choices (active K.val B.val) (links K.val B.val) h := by
  have a := firstRows R.property.1 R.property.2
  exact ⟨a.val,a.property.1,a.property.2.1,by rw [a.property.2.2,R.val.property,K.property]; omega⟩

def outputRows (S : Target .horizontal K B) :
    Choices (active K.val B.val) ((links K.val B.val).image Nat.succ) h := by
  have a := lastRows S.property.1 S.property.2
  exact ⟨a.val,a.property.1,a.property.2.1,by rw [a.property.2.2,S.val.property,B.property]; omega⟩

def sourceRows :
    Source .horizontal K B ≃ Choices (active K.val B.val) (links K.val B.val) h := by
  refine Equiv.ofBijective inputRows ⟨?_,?_⟩
  · intro R D e
    exact Subtype.ext (Subtype.ext (first_unique R.property.1 D.property.1
      (show active K.val R.val.val = active K.val D.val.val from congrArg Subtype.val e)))
  · intro P
    obtain ⟨R,v,w,e⟩ := realize_first thin P
    have sz : R.card = m+h := by rw [vertical_card v,K.property,e,P.property.2.2]
    exact ⟨⟨⟨R,sz⟩,v,w⟩,Subtype.ext e⟩

def targetRows :
    Target .horizontal K B ≃ Choices (active K.val B.val) ((links K.val B.val).image Nat.succ) h := by
  refine Equiv.ofBijective outputRows ⟨?_,?_⟩
  · intro S D e
    exact Subtype.ext (Subtype.ext (last_unique S.property.2 D.property.2
      (show active S.val.val B.val = active D.val.val B.val from congrArg Subtype.val e)))
  · intro Q
    obtain ⟨S,w,v,e⟩ := realize_last thin Q
    have sz : S.card = m+k := by
      have eq := vertical_card v
      rw [B.property,e,Q.property.2.2] at eq
      omega
    exact ⟨⟨⟨S,sz⟩,w,v⟩,Subtype.ext e⟩

variable {v : ℕ} (deg : h = (links K.val B.val).card + v)

def inLabels : Source .horizontal K B ≃ Basis (Component K.val B.val) v :=
  (sourceRows thin).trans (freeEquiv OrderDual.ofDual (Finset.filter_subset _ _) deg)

def outLabels : Target .horizontal K B ≃ Basis (Component K.val B.val) v :=
  (targetRows thin).trans (freeEquiv (upperRow K.val B.val) (up_active _ _)
    (by rw [Finset.card_image_of_injective _ Nat.succ_injective]; exact deg))

theorem in_rows (R : Source .horizontal K B) :
    (inLabels thin deg R).val.image (fun i => (OrderDual.ofDual i).val) =
      active K.val R.val.val \ links K.val B.val :=
  decode_free OrderDual.ofDual (inputRows R)

theorem out_rows (S : Target .horizontal K B) :
    (outLabels thin deg S).val.image (fun i => (upperRow K.val B.val i).val) =
      active S.val.val B.val \ (links K.val B.val).image Nat.succ :=
  decode_free (upperRow K.val B.val) (outputRows S)

end Fourier.DiagramWindow.Ribbon
