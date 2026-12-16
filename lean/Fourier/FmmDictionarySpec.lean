import Fourier.FmmOfferBinding

/-!
# Reference formulas for the three one-lane lookups

Packed dictionaries determine every digit, guard and transduction
operand, without choosing an inverse on malformed raw labels. The
semantic formulas are independent of the lane count and of padding.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior

namespace Rect
variable {n c h d b : ℕ} {Z : Type*}

structure Dictionary.Models (D : Dictionary h d) (label : Z ↪ Bits (d+1)) (mass : Z → ℕ)
    (pos : Z ↪ Fin (2^h)) : Prop where
  source : ∀ z, D.source (pos z) = label z
  weight : ∀ z, D.weight (pos z) = mass z
  empty : ∀ j, j ∉ Set.range pos → D.weight j = 0

theorem Bank.Packed.models {B : Bank n c h d b} {x : Bits n} {pos : Z ↪ Fin (2^h)}
    {label : Z ↪ Bits (d+1)} {mass : Z → ℕ} (p : B.Packed x pos label mass) :
    (B.dictionary x).Models label mass pos := ⟨p.source,p.weight,p.empty⟩

namespace Dictionary

def find (D : Dictionary h d) (b : ℕ) (word : Bits (d+1)) :=
  (∑ j : Fin (2^h), if D.source j = word then D.weight j else 0) % 2^b

variable {D : Dictionary h d} {pos : Z ↪ Fin (2^h)}
    {label : Z ↪ Bits (d+1)} {mass : Z → ℕ} (p : D.Models label mass pos)

include p in
theorem Models.present (z : Z) (cap : mass z < 2^b) : D.find b (label z) = mass z := by
  rw [find,Finset.sum_eq_single (pos z)]
  · rw [p.source,p.weight,if_pos rfl,Nat.mod_eq_of_lt cap]
  · intro j _ ne
    by_cases e : j ∈ Set.range pos
    · obtain ⟨y,rfl⟩ := e
      exact if_neg (by rw [p.source]; exact label.injective.ne (fun h => ne (congrArg pos h)))
    · simp [p.empty j e]
  · simp

include p in
theorem Models.absent (w : Bits (d+1)) (off : ∀ z, w ≠ label z) : D.find b w = 0 := by
  rw [find,Finset.sum_eq_zero]
  · simp
  intro j _
  by_cases e : j ∈ Set.range pos
  · obtain ⟨y,rfl⟩ := e
    rw [p.source,if_neg (off y).symm]
  · simp [p.empty j e]

variable [Fintype Z] {u : Bits (d+1)} {side : Bool} {tag : Z → Tag d}
  (link : ∀ z t, key side t (label z) = key (!side) t u ↔ tag z = t)
include p link

theorem Models.get (slot r : ℕ) (v : Bits (d+1)) :
    D.get b side slot u r v =
      (∑ z : Z, if Tag.number (tag z) = slot ∧ high r (label z) = v then mass z else 0) % 2^b := by
  unfold Dictionary.get
  cases he : Tag.decode d slot with
  | none =>
    have off (z : Z) : Tag.number (tag z) ≠ slot := by
      intro e; rw [←e,Tag.decode_number] at he; contradiction
    simp [off]
  | some t =>
    have eq (z : Z) : Tag.number (tag z) = slot ↔ tag z = t := by
      rw [←Tag.number_of_decode he,Tag.number_injective.eq_iff]
    refine congrArg (· % 2^b) ?_
    symm
    refine Fintype.sum_of_injective pos pos.injective _ _ ?_ ?_
    · intro j hj; simp [p.empty j hj]
    · intro z; simp only [eq,p.source,p.weight,link]

theorem Models.root (t : Tag d)
    (cap : (∑ z : Z, if tag z = t then mass z else 0) < 2^b) :
    D.root b side (Tag.number t) u = ∑ z : Z, if tag z = t then mass z else 0 := by
  rw [Dictionary.root,p.get link]
  have all (z : Z) : high (d+1) (label z) = fun _ => false :=
    funext fun j => if_neg j.isLt.not_ge
  simp only [Tag.number_injective.eq_iff,all,and_true,Nat.mod_eq_of_lt cap]

end Dictionary
end Rect

noncomputable section
namespace DictionarySpec
variable {a : Plan} {h : ℕ} {D : Rect.Dictionary h a.d}
  {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

theorem row_root {pos : X ↪ Fin (2^h)}
    (p : D.Models S.rowLabel S.rowWord pos) (t : Tag a.d) (j : Option Y) :
    D.root a.R true (Tag.number t) (S.colLabel j) = S.rowTotal t j := by
  have ht : (∑ i : X, if S.geom.common i j = t then S.rowWord i else 0) = S.rowTotal t j := by
    rw [Strict.rowTotal,Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro i _
    simp only [←Geometry.loc_iff (p := a), Geometry.location,(Tag.wire_injective a).eq_iff]
  rw [←ht]
  exact p.root (tag := fun i => S.geom.common i j)
    (fun i s => S.row_match i j s) t (ht.trans_lt (S.rowTotal_fit t j))

theorem col_root {pos : Option Y ↪ Fin (2^h)}
    (p : D.Models S.colLabel S.colWord pos) (t : Tag a.d) (i : X) :
    D.root a.R false (Tag.number t) (S.rowLabel i) = S.colTotal t i := by
  have ht : (∑ j : Option Y, if S.geom.common i j = t then S.colWord j else 0) = S.colTotal t i := by
    rw [Strict.colTotal,Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro j _
    simp only [←Geometry.loc_iff (p := a), Geometry.location,(Tag.wire_injective a).eq_iff]
  rw [←ht]
  exact p.root (tag := fun j => S.geom.common i j)
    (fun j s => S.col_match i j s) t (ht.trans_lt (S.colTotal_fit t i))

end DictionarySpec
end
end Fourier.Fmm
