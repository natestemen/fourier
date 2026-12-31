import Fourier.StaircaseProfileSigned
import Fourier.CutBinary

/-!
# Banks on a shared array of permutation digits

Every register also has a size field. A line uses the size address
at its first reserved slot. The other size fields remain unchanged.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Boolean.Compare CliffordT.Synthesis Young Strip
open RectangleSchedule.UnitGrid.Chunks.Binary RectangleSchedule.Geometry

abbrev Fields (m h : ℕ) := Fin h → Bits (m+2)
abbrev front (m h : ℕ) := h*(m+2)
abbrev size (m h q : ℕ) := front m h + (front m h+q)
abbrev wires (m h q p : ℕ) := size m h q + Digit.scratch (m+2) p + 1

variable {m h q s k : ℕ} (f : Fin s ↪ Fin h) (index : Fin h)

def data (w z : Fields m h) (tag : Bits q) : Bits (size m h q) :=
  Fin.append (fields w) (Fin.append (fields z) tag)

def state (p : ℕ) (w z : Fields m h) (tag : Bits q) : State (wires m h q p) :=
  Digit.ket _ (data w z tag) false

def update (g : GroupN k) (w : Fields m h) : Fields m h :=
  Function.extend f (fun j => Digit.binary (m+2) ((Factorial.pad (Factorial.digits g) j).val)) w

theorem update_at (g : GroupN k) (w : Fields m h) (j : Fin s) :
    update f g w (f j) = Digit.binary (m+2) ((Factorial.pad (Factorial.digits g) j).val) :=
  f.injective.extend_apply _ _ _

theorem update_away (g : GroupN k) (w : Fields m h) {j : Fin h} (e : j ∉ Set.range f) :
    update f g w j = w j := Function.extend_apply' _ _ _ e

def board (q : ℕ) (cap : s ≤ 2^(m+2)) : Digit.Bank (size m h q) (m+2) s where
  slots := ⟨fun p => (finProdFinEquiv (f p.1,p.2)).castAdd _,
    fun i j e => by
      obtain ⟨l,r⟩ := Prod.mk.inj (finProdFinEquiv.injective (Fin.castAdd_injective _ _ e))
      exact Prod.ext (f.injective l) r⟩
  sizeWord i := Fin.natAdd _ ((finProdFinEquiv (index,i)).castAdd q)
  apart := by
    intro i j eq
    have e := congrArg Fin.val eq
    simp only [Fin.val_natAdd,Function.Embedding.coeFn_mk,Fin.val_castAdd,front] at e
    have h := (finProdFinEquiv (f j.1,j.2)).isLt
    omega
  fits := cap

variable (w z : Fields m h) (tag : Bits q) (cap : s ≤ 2^(m+2))

theorem read : data w z tag ∘ (board f index q cap).sizeWord = z index := by
  funext i
  simp only [board,data,Function.comp_apply,Fin.append_right,Fin.append_left,field_at]

theorem fresh (empty : ∀ i, w (f i) = blank _) :
    (board f index q cap).Zero (data w z tag) := by
  intro i
  rw [board,data]
  simp only [Function.Embedding.coeFn_mk,Fin.append_left,field_at,empty]
  rfl

theorem encoded (e : (board f index q cap).size (data w z tag) = k) (g : GroupN k) :
    (board f index q cap).encodeAt (data w z tag) e g = data (update f g w) z tag := by
  cases e
  let a := board f index q cap
  let x := data w z tag
  change a.put x (Factorial.bankEquiv (a.size_le x) g) = _
  funext i
  by_cases hit : i ∈ Set.range a.slots
  · obtain ⟨⟨j,l⟩,rfl⟩ := hit
    rw [Digit.Bank.put,a.slots.injective.extend_apply]
    simp only [a,board,Function.Embedding.coeFn_mk,data,Fin.append_left,field_at,update_at]
    rfl
  · rw [Digit.Bank.put,Function.extend_apply' _ _ _ hit]
    cases i using Fin.addCases with
    | right i => simp only [x,data,Fin.append_right]
    | left i =>
      obtain ⟨⟨j,l⟩,rfl⟩ := finProdFinEquiv.surjective i
      have away : j ∉ Set.range f := by
        rintro ⟨j,rfl⟩
        exact hit ⟨(j,l),rfl⟩
      simp only [x,data,Fin.append_left,field_at,update_away f _ _ away]

theorem issue (K : Routine) (p : ℕ) (σ : Orientation)
    (empty : ∀ i, w (f i) = blank _) (e : value (z index) = k) (le : k ≤ s) :
    (signed (board f index q cap) K p σ).exactOp (state p w z tag) =
      ∑ g : GroupN k, (Shuffle.perm σ k).amp g • state p (update f g w) z tag := by
  rw [state,column _ K p σ _ (fresh f index w z tag cap empty)
    ((congrArg value (read f index w z tag cap)).trans e) le]
  exact Finset.sum_congr rfl fun g _ => congrArg (fun x => (Shuffle.perm σ k).amp g •
    Digit.ket (Digit.scratch (m+2) p) x false) (encoded _ _ _ _ _ _ _ g)

end Fourier.Staircase.Profile.Factor
