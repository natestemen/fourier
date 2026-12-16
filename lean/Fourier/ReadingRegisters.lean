import Fourier.ReadingLayout

/-!
# Simultaneous tableau registers in a chunk

The public pair of band and slab indices determines a disjoint label
interval. All intervals together cover the chunk. Changing the filling
on one interval fixes each other register, even after arbitrary previous
refills. This realizes the tensor of local tableau bases inside a
single ambient irreducible representation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Layout Band
variable {n b : ℕ} (A : Shape n)

abbrev Tag (b : ℕ) := Fin (t b) × Fin (count b)
abbrev tile (p : Tag b) := localSlab A b p.1 p.2
abbrev Site (p : Tag b) := Fin (volume A b p.1 p.2)
abbrev Registers (b : ℕ) := ∀ p : Tag b, Tableau (tile A p)
abbrev Labels (b : ℕ) := Σ p : Tag b, Site A p

def wire (p : Tag b) := (carrier A b p.1 p.2).slot

theorem pos_mono (j : ℕ) : Monotone (position A b j) :=
  monotone_nat_of_le_succ fun a => by rw [← position_next];omega

theorem wire_inj (p : Tag b) : Function.Injective (wire A p) :=
  (carrier A b p.1 p.2).inj_slot

theorem wire_lt {p q : Tag b}
    (ord : p.1 < q.1 ∨ p.1 = q.1 ∧ p.2 < q.2) (a : Site A p) (c : Site A q) :
    wire A p a < wire A q c := by
  obtain ⟨j,i⟩ := p
  obtain ⟨k,l⟩ := q
  dsimp only at ord
  rcases ord with lt | ⟨rfl,lt⟩
  · exact earlier_band A lt
      (slot _ _ _ (diagram A j) a) (slot _ _ _ (diagram A k) c)
  · have h := pos_mono (b := b) A j (show i.val+1 ≤ l.val from lt)
    rw [← position_next] at h
    change ((carrier A b j i).slot a).val < ((carrier A b j l).slot c).val
    rw [carrier_pos,carrier_pos]
    have := a.isLt
    change a.val < volume A b j i at this
    omega

def locate (a : Labels A b) := wire A a.1 a.2

theorem locate_inj : Function.Injective (locate (b := b) A) := by
  rintro ⟨p,i⟩ ⟨q,k⟩ e
  by_cases h : p = q
  · subst q
    exact congrArg (Sigma.mk p) (wire_inj A p e)
  have : p.1 ≠ q.1 ∨ p.2 ≠ q.2 := by
    by_contra! he
    exact h (Prod.ext he.1 he.2)
  rcases lt_trichotomy p.1 q.1 with lt|eq|gt
  · exact False.elim ((wire_lt A (.inl lt) i k).ne e)
  · rcases lt_or_gt_of_ne (this.resolve_left (not_not.mpr eq)) with lt|gt
    · exact False.elim ((wire_lt A (.inr ⟨eq,lt⟩) i k).ne e)
    · exact False.elim ((wire_lt A (.inr ⟨eq.symm,gt⟩) k i).ne e.symm)
  · exact False.elim ((wire_lt A (.inl gt) k i).ne e.symm)

theorem apart {p q : Tag b} (ne : p ≠ q) (i : Site A p) :
    wire A p i ∉ Set.range (wire A q) := by
  rintro ⟨k,h⟩
  exact ne (congrArg Sigma.fst (locate_inj A (a₁ := ⟨p,i⟩) (a₂ := ⟨q,k⟩) h.symm))

variable (sch : Schedule b) (fit : n ≤ w b)

def tiling (sch : Schedule b) (fit : n ≤ w b) : Labels A b ≃ Fin n := by
  refine Equiv.ofBijective (locate A) ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨locate_inj A,?_⟩)
  rw [Fintype.card_sigma,Fintype.sum_prod_type]
  simp only [Site,Fintype.card_fin]
  simpa only [← Fin.sum_univ_eq_sum_range] using public_sum A sch fit

def R (p : Tag b) := slabRow (direction (w b)) p.1 (mark A b p.1 p.2)
def C (p : Tag b) := slabCol (direction (w b)) p.1 (mark A b p.1 p.2)

def Realizes (v : Registers A b) (T : Tableau A) : Prop :=
  ∀ p (i : Site A p), T.box (wire A p i) = translate (R A p) (C A p) ((v p).box i)

def defaultSeed (b : ℕ) : Registers A b :=
  fun p => seed (direction (w b) p.1) (tile A p)

theorem initial_realizes : Realizes A (defaultSeed A b) (index A b) :=
  fun p => slab_box A (direction (w b)) _ p.1.isLt _ _

end Fourier.Contents.Reading
