import Fourier.SecondaryStart

/-!
# Every stored branch prepares the required band copies

Restriction to a complete row band gives its horizontal reading
seed in the physical interval, with the rest of the word and all
other chunk registers allowed as multiplicity coordinates. No
factorization assumption on the incoming state is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Chunks
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit Seeds

variable {X : Type} {N n j s v : ℕ} {P : Plan N} {D : Action N X} {z : X → ℂ}

theorem at_block {a k b : ℕ} (ha : a+n ≤ N) (hb : b+k ≤ N)
    (A : Shape n) (l : ℕ) (pos : b = a + Reading.offset .horizontal A.val (Reading.first l))
    (vol : k = (Reading.block A l).card)
    (prep : Seeded (fun g => D (Benes.put a ha g)) A false z) :
    ∃ μ : Shape k, μ.val = Reading.block A l ∧
      Seeded (fun g => D (Benes.put b hb g)) μ false z := by
  subst b
  subst k
  let B := Reading.band .horizontal (Reading.first l) (Reading.width l) A
  have cap : Reading.offset .horizontal A.val (Reading.first l) + (Reading.block A l).card ≤ n := by
    rw [Reading.block_size]
    exact (Reading.offset_le _ _ _).trans_eq A.property
  obtain ⟨J,f,rfl⟩ := prep
  refine ⟨Reading.diagram A l,rfl,J ∘ B.fill,?_,?_⟩
  · have emb (g : GroupN (Reading.block A l).card) :
        Benes.put _ hb g = Benes.put a ha (B.embed g) := by
      rw [← Benes.put_put ha cap]
      rfl
    intro g i
    dsimp only
    rw [emb]
    exact restrict_band B f g i
  · exact congrArg J (Reading.restore .horizontal (Reading.first l) (Reading.width l) A).symm

variable (m : File P v j) (full : Full m)

theorem prepared_chunk (law : Law D) (i : Key j) (z : X → ℂ) :
    Seeded (family P v D false i) (savedShapes m full i.1 i.2) false
      (store 0 (family P v D false) (keys j) z m) := by
  have h := store_prepared 0 (laws P v law false) (independent P v law)
    (keys j) (unique j) z m i (member i)
  rw [(full i).choose_spec] at h
  obtain ⟨J,f,e⟩ := h
  rw [row_index] at e
  exact ⟨J,f,e⟩

theorem width_fit (A : Shapes P v j) (cov : Covers P s j (volume A)) :
    P.a + width (volume A) (initial false s j) ≤ N := by
  change P.a + width (volume A) (slots false s j ++ slots true s j) ≤ N
  rw [width_append,cov.first,cov.second]
  exact Benes.width_fit _

theorem prepared_band (law : Law D) (stop : v < 2^s) (cov : Covers P s j (volume (savedShapes m full)))
    (i : Key j) {l : ℕ} (lt : l < s) (z : X → ℂ) :
    let A := savedShapes m full
    ∃ μ : Shape (volume A (tag i l)), μ.val = Reading.block (A i.1 i.2) l ∧
      Seeded (carriers D P.a (volume A) (initial false s j) (tag i l)) μ false
        (store 0 (family P v D false) (keys j) z m) := by
  dsimp only
  have loc := tag_loc _ stop cov i lt
  unfold carriers
  rw [embed_mem loc.mem (width_fit _ cov)]
  apply at_block (fit P v false i) _ _ l (tag_start _ stop cov i lt) _
    (prepared_chunk m full law i z)
  simp only [volume,tag,dif_pos i.2.isLt]
  rfl

end Fourier.Secondary.Chunks
