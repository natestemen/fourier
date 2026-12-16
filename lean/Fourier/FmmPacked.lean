import Fourier.FmmTagBank

/-!
# Instantiating the batch on the strict Cauchy mass dictionaries

The table requires an injection of occupied slots, the label and mass
at each of these, and zero mass elsewhere. In particular it need not be
sorted. Validity is pointwise on the input word and a request slot. It
does not constrain a circuit on other basis states.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior

namespace Rect.Bank
variable {n k h d b g : ℕ} {Z : Type*} (B : Bank n k h d b) (x : Bits n)

structure Packed (pos : Z ↪ Fin (2^h)) (label : Z → Bits (d+1)) (mass : Z → ℕ) : Prop where
  zero : B.tape.values x B.z = false
  one : B.tape.values x B.one = true
  source : ∀ z, B.tape.values x ∘ B.source (pos z) = label z
  weight : ∀ z, read B.tape (B.val (pos z)) x = mass z
  empty : ∀ j, j ∉ Set.range pos → read B.tape (B.val j) x = 0

variable {B x} {pos : Z ↪ Fin (2^h)} {label : Z → Bits (d+1)} {mass : Z → ℕ}
  (p : B.Packed x pos label mass)

include p in
theorem Packed.preserve {l : ℕ} (le : k ≤ l) (Q : Program n l) (keep : Keeps B.tape Q) :
    (B.inheritTape le Q).Packed x pos label mass := by
  refine ⟨(keep.use le x _).trans p.zero,(keep.use le x _).trans p.one,
    fun z => ?_,fun z => (keep.read le x _).trans (p.weight z),
    fun j hj => (keep.read le x _).trans (p.empty j hj)⟩
  exact Eq.trans (funext fun j => keep.use le x _) (p.source z)

variable [Fintype Z] {side : Bool} {i : Fin (2^h)} {r : ℕ}
  {tag : Z → Tag d} {future : Bits (d+1)}
  (keys : ∀ z t, key side t (label z) = key (!side) t (B.tape.values x ∘ B.request i) ↔
    tag z = t) (query : B.tape.values x ∘ B.future i = future)

include p keys query in
theorem Packed.total (t : Tag d) :
    B.total side t r x i =
      ∑ z : Z, if tag z = t ∧ high r (label z) = high r future then mass z else 0 := by
  symm
  refine Fintype.sum_of_injective pos pos.injective _ _ ?_ ?_
  · intro j hj
    simp [p.empty j hj]
  · intro z
    simp only [p.source,p.weight,query,keys]

include p keys query in
theorem Packed.answer (j : ℕ) :
    B.answer side r x i j =
      (∑ z : Z, if Tag.number (tag z) = j ∧ high r (label z) = high r future
        then mass z else 0) % 2^b := by
  unfold Bank.answer
  cases e : Tag.decode d j with
  | none =>
    have no (z : Z) : Tag.number (tag z) ≠ j := by
      intro he
      rw [←he,Tag.decode_number] at e
      contradiction
    simp [no]
  | some t =>
    have eq (z : Z) : Tag.number (tag z) = j ↔ tag z = t := by
      rw [←Tag.number_of_decode e,Tag.number_injective.eq_iff]
    simp only [p.total keys query,eq]

include p keys query in
theorem Packed.read_at (addr : Fin (2^h) → Word g (n+k)) {j : ℕ}
    (hj : read B.tape (addr i) x = j) :
    value (fun u => (B.run side r addr).bits x (i.val,u)) =
      (∑ z : Z, if Tag.number (tag z) = j ∧ high r (label z) = high r future
        then mass z else 0) % 2^b := by
  rw [B.run_correct _ _ _ _ p.zero p.one,hj]
  exact p.answer keys query _

include p keys in
theorem Packed.root (addr : Fin (2^h) → Word g (n+k)) (t : Tag d)
    (hj : read B.tape (addr i) x = Tag.number t)
    (cap : (∑ z : Z, if tag z = t then mass z else 0) < 2^b) :
    value (fun u => (B.run side (d+1) addr).bits x (i.val,u)) =
      ∑ z : Z, if tag z = t then mass z else 0 := by
  rw [B.run_correct _ _ _ _ p.zero p.one,hj,Bank.answer,Tag.decode_number]
  have e (v w : Bits (d+1)) : high (d+1) v = high (d+1) w :=
    (high_eq _ _ _).mpr (fun j hj => (j.isLt.not_ge hj).elim)
  change B.total side t (d+1) x i % 2^b = _
  rw [p.total keys rfl]
  refine Eq.trans (congrArg (· % 2^b) ?_) (Nat.mod_eq_of_lt cap)
  apply Finset.sum_congr rfl
  intro z _
  simp only [e (label z) (B.tape.values x ∘ B.future i),and_true]

end Rect.Bank

noncomputable section
namespace Strict
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

theorem row_match (i : X) (j : Option Y) (t : Tag a.d) :
    Rect.key true t (S.rowLabel i) = Rect.key false t (S.colLabel j) ↔ S.geom.common i j = t := by
  change Rect.key true t (Rect.address _ (some (S.x i))) =
    Rect.key false t (Rect.address _ (S.geom.y j)) ↔ _
  rw [Rect.key_row _ (S.x_grid i),Rect.key_col _ (S.column_grid j),S.rect_equal]
  exact ⟨fun e => Tag.unique (S.geom.common_match i j) e,
    fun e => e ▸ S.geom.common_match i j⟩

theorem col_match (i : X) (j : Option Y) (t : Tag a.d) :
    Rect.key false t (S.colLabel j) = Rect.key true t (S.rowLabel i) ↔ S.geom.common i j = t := by
  rw [eq_comm,S.row_match]

variable {n k h g : ℕ} {B : Rect.Bank n k h a.d a.R} {x : Bits n} {u : Fin (2^h)}
    {addr : Fin (2^h) → Word g (n+k)} {t : Tag a.d}

theorem row_root {pos : X ↪ Fin (2^h)} {j : Option Y}
    (p : B.Packed x pos S.rowLabel S.rowWord)
    (query : B.tape.values x ∘ B.request u = S.colLabel j)
    (slot : read B.tape (addr u) x = Tag.number t) :
    value (fun v => (B.run true (a.d+1) addr).bits x (u.val,v)) = S.rowTotal t j := by
  have ht : (∑ i : X, if S.geom.common i j = t then S.rowWord i else 0) = S.rowTotal t j := by
    rw [rowTotal,Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro i _
    simp only [←Geometry.loc_iff (p := a), Geometry.location,(Tag.wire_injective a).eq_iff]
  rw [←ht]
  exact p.root (tag := fun i => S.geom.common i j)
    (fun i r => by rw [query]; exact S.row_match i j r) _ _ slot
    (ht.trans_lt (S.rowTotal_fit t j))

theorem col_root {pos : Option Y ↪ Fin (2^h)} {i : X}
    (p : B.Packed x pos S.colLabel S.colWord)
    (query : B.tape.values x ∘ B.request u = S.rowLabel i)
    (slot : read B.tape (addr u) x = Tag.number t) :
    value (fun v => (B.run false (a.d+1) addr).bits x (u.val,v)) = S.colTotal t i := by
  have ht : (∑ j : Option Y, if S.geom.common i j = t then S.colWord j else 0) = S.colTotal t i := by
    rw [colTotal,Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro j _
    simp only [←Geometry.loc_iff (p := a), Geometry.location,(Tag.wire_injective a).eq_iff]
  rw [←ht]
  exact p.root (tag := fun j => S.geom.common i j)
    (fun j r => by rw [query]; exact S.col_match i j r) _ _ slot
    (ht.trans_lt (S.colTotal_fit t i))

end Strict
end
end Fourier.Fmm
