import Fourier.OpenRadixNames

/-!
# Exact cleanup of both old-permutation registers

A product of independent active-run permutations can be prepared and
relabeled. Its amplitudes separate into the desired matching state
and two unit vectors on the shorter old runs. Applying their adjoints
gives exactly the clean three-register state in the open encoder.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Shuffle
open Young Contents Strip DiagramWindow InputStrip Edge Inbound
open scoped Fourier.RectangleSchedule.Geometry.Shuffle
variable {r q k : ℕ} {g : Geometry}

def State.Normalized (u : State) [Fintype u.Label] :=
  (∑ z, conj (u.amp z) * u.amp z) = 1

instance perm_finite (d : Orientation) (k : ℕ) : Fintype (perm d k).Label :=
  inferInstanceAs (Fintype (GroupN k))

instance product_finite (u v : State) [Fintype u.Label] [Fintype v.Label] :
    Fintype (u ⊗ₛ v).Label :=
  inferInstanceAs (Fintype (u.Label × v.Label))

instance family_finite (F : ℕ → State) (r : ℕ) [∀ i, Fintype (F i).Label] :
    Fintype (family F r).Label :=
  inferInstanceAs (Fintype (∀ i : Fin r, (F i.val).Label))

theorem perm_norm (d : Orientation) (k : ℕ) : (perm d k).Normalized := by
  have ch (p : GroupN k) : (d.character p : ℂ) * (d.character p : ℂ) = 1 := by
    have e : d.character p = d.character p⁻¹ := by cases d <;> simp [Orientation.character]
    rw [← Complex.ofReal_mul,← Complex.ofReal_one]
    exact congrArg Complex.ofReal ((congrArg (d.character p * ·) e).trans
      (Young.Cut.character_cancel d p))
  have h : conj (Law.root k) = Law.root k := Complex.conj_ofReal _
  change (∑ p : GroupN k, conj ((d.character p : ℂ) / Law.root k) *
    ((d.character p : ℂ) / Law.root k)) = 1
  simp only [map_div₀,Complex.conj_ofReal,h,div_mul_div_comm,ch,Finset.sum_const,Finset.card_univ,
    nsmul_eq_mul,GroupN,Fintype.card_perm,Fintype.card_fin,← Law.root_sq]
  exact (mul_one_div _ _).trans (div_self (mul_ne_zero (Law.root_ne _) (Law.root_ne _)))

theorem family_norm (F : ℕ → State) [∀ i, Fintype (F i).Label]
    (h : ∀ i, (F i).Normalized) (n : ℕ) : (family F n).Normalized := by
  change (∑ z : (i : Fin n) → (F i.val).Label, conj (∏ i, (F i.val).amp (z i)) *
    (∏ i, (F i.val).amp (z i))) = 1
  simp only [map_prod,← Finset.prod_mul_distrib]
  rw [← Fintype.prod_sum (κ := fun i : Fin n => (F i.val).Label)
    (fun i z => conj ((F i.val).amp z) * (F i.val).amp z)]
  exact Finset.prod_eq_one fun i _ => h i.val

theorem product_norm (u v : State) [Fintype u.Label] [Fintype v.Label]
    (a : u.Normalized) (b : v.Normalized) : (u ⊗ₛ v).Normalized := by
  change (∑ z : u.Label × v.Label, conj (u.amp z.1 * v.amp z.2) *
    (u.amp z.1 * v.amp z.2)) = 1
  unfold State.Normalized at a b
  rw [Fintype.sum_prod_type]
  simp only [map_mul,mul_mul_mul_comm (conj (u.amp _)) _ (u.amp _),← Finset.mul_sum,b,mul_one,a]

variable (s : g.Opposite r q) (x : g.OpenInput r q)
    (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

abbrev full := fullRows g r ⊗ₛ fullCols g q
abbrev oldPair := oldRows x ⊗ₛ oldCols x

instance oldRows_finite : Fintype (oldRows x).Label := by
  unfold oldRows rowPerms
  infer_instance

instance oldCols_finite : Fintype (oldCols x).Label := by
  unfold oldCols
  infer_instance

theorem oldPair_norm : (oldPair x).Normalized := by
  apply product_norm
  · unfold oldRows rowPerms
    exact family_norm _ (fun _ => perm_norm _ _) _
  · unfold oldCols
    exact family_norm _ (fun _ => perm_norm _ _) _

include uniform in
def withOld (a : Sorted s x) (p : (oldPair x).Label) : ℂ :=
  (full (g := g) (r := r) (q := q)).amp ((bothAxes s x d uniform).run.symm (a,p))

theorem Wiring.inv_product {u v w : State} (e : u ≃ₛ v ⊗ₛ w) (a : v.Label) (b : w.Label) :
    u.amp (e.run.symm (a,b)) = v.amp a * w.amp b := by
  rw [← e.correct,e.run.apply_symm_apply];rfl

include uniform in
theorem withOld_eq (a : Sorted s x) (p : (oldPair x).Label) :
    withOld s x d uniform a p = normalizedMatching s x a.val.val * (oldPair x).amp p :=
  Wiring.inv_product (bothAxes s x d uniform) a p

include uniform in
def undo (a : Sorted s x) := ∑ p, conj ((oldPair x).amp p) * withOld s x d uniform a p

include uniform in
theorem undo_eq (a : Sorted s x) : undo s x d uniform a = normalizedMatching s x a.val.val := by
  have h := oldPair_norm x
  unfold State.Normalized at h
  simp only [undo,withOld_eq,mul_left_comm _ (normalizedMatching s x a.val.val),
    ← Finset.mul_sum,h,mul_one]

include uniform in
theorem clean_preparation (z : Registers s x) :
    rowState x (Packet.reference _) z.1 * columnState x (Packet.reference _) z.2.1 *
      undo s x d uniform z.2.2 = prepared s x z := by
  rw [undo_eq,prepared_eq]

end Fourier.RectangleSchedule.Geometry.Shuffle

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)

def openAmplitude (a : W.PreparedInput Y zR zC) :=
  rowState a.1 (Packet.reference _) a.2.val.1 *
    columnState a.1 (Packet.reference _) a.2.val.2.1 *
    Shuffle.undo (W.contracted_signs Y zR zC) a.1 (W.orient true) (fun _ _ => rfl) a.2.val.2.2

theorem openAmplitude_eq (a : W.PreparedInput Y zR zC) :
    W.openAmplitude Y zR zC a = Inbound.prepared (W.contracted_signs Y zR zC) a.1 a.2.val :=
  Shuffle.clean_preparation (W.contracted_signs Y zR zC) a.1 (W.orient true)
    (fun _ _ => rfl) a.2.val

include hc in
theorem expand_permutations (v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ) :
    W.expandInput Y sch zR zC hc v =
      ∑ z : W.PreparedInput Y zR zC, (v z.1 * W.openAmplitude Y zR zC z) •
        (Pi.single (W.directPack Y sch zR zC hc z) 1 :
          (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ) := by
  simp only [openAmplitude_eq]
  exact W.expand_direct Y sch zR zC hc v

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
