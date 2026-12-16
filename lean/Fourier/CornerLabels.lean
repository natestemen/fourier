import Fourier.DiagramWindow

/-!
# Retained boundary labels as sets of row numbers

Index zero is the possible input star and the first output row.
Index i+1 is old row i or output row i+1. Exactly the strict lower
inequalities survive, and equality at the upper bound forces both
associated labels. The labels are recovered by testing membership
in the set of row numbers.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow

open Boundary Exterior
variable {R S : YoungDiagram} {h : ℕ} (c : Compatible R S)

def Active (R S : YoungDiagram) : ℕ → Prop
  | 0 => True
  | i+1 => S.rowLen (i+1) < R.rowLen i

theorem active_bound {k : ℕ} (a : Active R S k) : k ≤ R.card + S.card := by
  cases k with
  | zero => exact Nat.zero_le _
  | succ i =>
    change S.rowLen (i+1) < R.rowLen i at a
    by_contra! h
    have := R.rowLen_anti _ _ (show R.card + S.card ≤ i by omega)
    have := (padded R S).1
    omega

def key (a : (nodes c).Label) : ℕ := (OrderDual.ofDual a).val.val

theorem key_injective : Function.Injective (key c) :=
  fun _ _ he => OrderDual.ofDual.injective (Subtype.ext (Fin.ext he))

theorem key_active (a : (nodes c).Label) : Active R S (key c a) := by
  have ha := (OrderDual.ofDual a).property
  unfold key
  generalize (OrderDual.ofDual a).val = i at ha ⊢
  cases i using Fin.cases with
  | zero => trivial
  | succ i =>
    rw [(nodes c).keep_succ] at ha
    simp only [nodes,ofRows,Fin.val_succ] at ha
    change S.rowLen (i.val+1) < R.rowLen i.val
    omega

theorem exists_key {k : ℕ} (a : Active R S k) : ∃ u, key c u = k := by
  have bd := active_bound a
  cases k with
  | zero => exact ⟨(nodes c).interlaced.star,rfl⟩
  | succ i =>
    let j : Fin (R.card+S.card) := ⟨i,bd⟩
    have hj : j.succ ∈ (nodes c).keep := by
      rw [(nodes c).keep_succ]
      simp only [nodes,ofRows,Fin.val_succ,j]
      change S.rowLen (i+1) < R.rowLen i at a
      omega
    exact ⟨OrderDual.toDual ⟨j.succ,hj⟩,rfl⟩

theorem tied_active {i : ℕ} (t : R.rowLen i = S.rowLen i + 1) :
    Active R S i ∧ Active R S (i+1) := by
  constructor
  · cases i with
    | zero => trivial
    | succ i =>
      change S.rowLen (i+1) < R.rowLen i
      have := R.rowLen_anti i (i+1) (Nat.le_succ _)
      omega
  · change S.rowLen (i+1) < R.rowLen i
    have := S.rowLen_anti i (i+1) (Nat.le_succ _)
    omega

/-- An equality in the retained table can occur only in the same
geometric row. The alternative equality was deleted. -/
theorem key_tie (a d : (nodes c).Label) :
    (nodes c).table.normalized.p a = some ((nodes c).table.normalized.q d) ↔
      ∃ i, R.rowLen i = S.rowLen i + 1 ∧ key c a = i+1 ∧ key c d = i := by
  let b := nodes c
  change b.table.p a = some (b.table.q d) ↔ _
  constructor
  · intro h
    obtain ⟨i,hi,he⟩ := b.col_some a _ h
    have hz : b.y i = b.x (OrderDual.ofDual d).val := Int.cast_injective he
    have hm := b.surviving a i hi
    rw [hi,hz] at hm
    have h₁ := b.xd.lt_iff_gt.mp hm
    have h₂ := b.xd.le_iff_ge.mp (show b.x (OrderDual.ofDual d).val ≤ b.x i.castSucc by
      rw [← hz]; exact b.upper i)
    have hd : (OrderDual.ofDual d).val = i.castSucc := Fin.ext (by
      simp only [Fin.lt_def,Fin.le_def,Fin.val_succ,Fin.val_castSucc] at h₁ h₂ ⊢
      omega)
    refine ⟨i.val,?_,congrArg Fin.val hi,congrArg Fin.val hd⟩
    rw [hd] at hz
    simp only [b,nodes,ofRows,Fin.val_castSucc] at hz
    omega
  · rintro ⟨i,he,ha,hd⟩
    have bd := active_bound (tied_active he).2
    let j : Fin (R.card + S.card) := ⟨i,bd⟩
    have hi : (OrderDual.ofDual a).val = j.succ := Fin.ext ha
    have hk : (OrderDual.ofDual d).val = j.castSucc := Fin.ext hd
    change b.rawCol (OrderDual.ofDual a).val = some (b.x (OrderDual.ofDual d).val : ℝ)
    rw [hi,hk]
    change some (b.y j : ℝ) = some (b.x j.castSucc : ℝ)
    congr 2
    simp only [b,nodes,ofRows,Fin.val_castSucc,j]
    omega


/-- On output a tie forces row i, on input it forces ordinary slot i+1. -/
def required (out : Bool) (i : ℕ) : ℕ := if out then i else i+1

abbrev Raw (R S : YoungDiagram) (h : ℕ) (out : Bool) :=
  {F : Finset ℕ // F.card = h ∧ (∀ j ∈ F, Active R S j) ∧
    ∀ i, R.rowLen i = S.rowLen i + 1 → required out i ∈ F}

variable (out : Bool)

def marked (a : (nodes c).Label) : Prop :=
  if out then (nodes c).table.normalized.forceOut a else (nodes c).table.normalized.forceIn a

theorem marked_iff (a : (nodes c).Label) :
    marked c out a ↔ ∃ i, R.rowLen i = S.rowLen i + 1 ∧ key c a = required out i := by
  cases out with
  | false =>
    change (∃ d, (nodes c).table.normalized.p a =
      some ((nodes c).table.normalized.q d)) ↔ _
    constructor
    · rintro ⟨d,hd⟩
      obtain ⟨i,hi,ha,_⟩ := (key_tie c a d).mp hd
      exact ⟨i,hi,ha⟩
    · rintro ⟨i,hi,ha⟩
      obtain ⟨d,hd⟩ := exists_key c (tied_active hi).1
      exact ⟨d,(key_tie c a d).mpr ⟨i,hi,ha,hd⟩⟩
  | true =>
    change (∃ d, (nodes c).table.normalized.p d =
      some ((nodes c).table.normalized.q a)) ↔ _
    constructor
    · rintro ⟨d,hd⟩
      obtain ⟨i,hi,_,ha⟩ := (key_tie c d a).mp hd
      exact ⟨i,hi,ha⟩
    · rintro ⟨i,hi,ha⟩
      obtain ⟨d,hd⟩ := exists_key c (tied_active hi).2
      exact ⟨d,(key_tie c d a).mpr ⟨i,hi,hd,ha⟩⟩

abbrev Letters (h : ℕ) := {L : Basis (nodes c).Label h // ∀ a, marked c out a → a ∈ L.val}

def unpack (P : Letters c out h) : Raw R S h out := by
  refine ⟨P.val.val.image (key c), (Finset.card_image_of_injective _ (key_injective c)).trans
    P.val.property, ?_, ?_⟩
  · intro j hj
    obtain ⟨a,_,rfl⟩ := Finset.mem_image.mp hj
    exact key_active c a
  · intro i hi
    have hact : Active R S (required out i) := by
      cases out
      · exact (tied_active hi).2
      · exact (tied_active hi).1
    obtain ⟨a,ha⟩ := exists_key c hact
    exact Finset.mem_image.mpr
      ⟨a,P.property a ((marked_iff c out a).mpr ⟨i,hi,ha⟩),ha⟩

private def retained (F : Finset ℕ) : Finset (nodes c).Label :=
  Finset.univ.filter fun a => key c a ∈ F

private theorem recover (F : Raw R S h out) : (retained c F.val).image (key c) = F.val := by
  ext j
  constructor
  · intro hj
    obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hj
    exact (Finset.mem_filter.mp ha).2
  · intro hj
    obtain ⟨a,rfl⟩ := exists_key c (F.property.2.1 _ hj)
    exact Finset.mem_image.mpr ⟨a,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hj⟩,rfl⟩

def pack (F : Raw R S h out) : Letters c out h := by
  refine ⟨⟨retained c F.val,?_⟩,?_⟩
  · rw [← Finset.card_image_of_injective _ (key_injective c), recover c out F]
    exact F.property.1
  · intro a ha
    obtain ⟨i,hi,he⟩ := (marked_iff c out a).mp ha
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,he.symm ▸ F.property.2.2 i hi⟩

def rawEquiv (h : ℕ) : Letters c out h ≃ Raw R S h out where
  toFun := unpack c out
  invFun := pack c out
  left_inv P := by
    apply Subtype.ext
    apply Subtype.ext
    change retained c (P.val.val.image (key c)) = P.val.val
    ext a
    simp [retained, (key_injective c).eq_iff]
  right_inv F := Subtype.ext (recover c out F)

@[simp] theorem mem_unpack (P : Letters c out h) (a : (nodes c).Label) :
    key c a ∈ (unpack c out P).val ↔ a ∈ P.val.val := by
  change key c a ∈ P.val.val.image (key c) ↔ _
  simp [(key_injective c).eq_iff]

end Fourier.DiagramWindow
