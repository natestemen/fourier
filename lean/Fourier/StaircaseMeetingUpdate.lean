import Fourier.StaircaseMeetingAssign

/-!
# Relabeling a padded ordinary cut in one work bank

Copy the old short cut to a temporary location and clean its original
position. This leaves the front of the bank free for the two tableau
words, with the exterior tag at the far end. Reversible evaluation
of the two compact jobs removes the temporary copy.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Assign
open CliffordT

variable {α : Type} {m n k p r : ℕ}

theorem pad_eq (h : n ≤ m) (x : Bits n) : Staircase.pad h x = Source.pad h x := by
  funext j
  let i := finCongr (Nat.add_sub_of_le h).symm j
  have val : i.val = j.val := rfl
  change Fin.append x (blank (m-n)) i = _
  rw [Source.pad,← val]
  cases i using Fin.addCases with
  | left i =>
    rw [Fin.append_left,dif_pos (show (i.castAdd (m-n)).val < n from i.isLt)]
    rfl
  | right i =>
    rw [Fin.append_right,dif_neg (by simp)]
    rfl

theorem pad_lift (h : n ≤ m) (x : Bits n) :
    lift (Source.wires h) x = Staircase.pad h x := by
  rw [pad_eq]
  apply unique
  · exact Source.pad_wire _ x
  · exact fun j miss => Source.pad_outside _ _ _ (le_of_not_gt fun h => miss ⟨⟨_,h⟩,rfl⟩)

def dst (h : p ≤ m) (r : ℕ) : Fin (p+r) ↪ Fin (m+r) :=
  join (Source.wires (h.trans (Nat.le_add_right m r)))
    ⟨Fin.natAdd m,Fin.natAdd_injective _ _⟩
    (fun i j => by simp [Source.wires,Fin.ext_iff];omega)

theorem dst_left (h : p ≤ m) (i : Fin p) :
    dst h r (i.castAdd _) = (Source.wires h i).castAdd r := by
  simp [dst,join,Source.wires,Fin.ext_iff]

theorem dst_lift (h : p ≤ m) (x : Bits p) (y : Bits r) :
    lift (dst h r) (Fin.append x y) = Fin.append (Staircase.pad h x) y := by
  rw [pad_eq]
  apply unique
  · intro i
    cases i using Fin.addCases with
    | left i =>
      rw [dst_left,Fin.append_left,Fin.append_left,Source.pad_wire]
    | right i => simp [dst,join]
  · intro j miss
    cases j using Fin.addCases with
    | left i =>
      rw [Fin.append_left]
      refine Source.pad_outside _ _ _ (le_of_not_gt fun w => miss ⟨(⟨_,w⟩ : Fin p).castAdd _,?_⟩)
      exact dst_left h ⟨i.val,w⟩
    | right i => exact (miss ⟨Fin.natAdd p i,by simp [dst,join]⟩).elim

def lane (m r : ℕ) (h : p+n ≤ m) : Fin n ↪ Fin (m+r) :=
  (⟨Fin.natAdd p,Fin.natAdd_injective _ _⟩ : Fin n ↪ Fin (p+n)).trans
    (Source.wires (h.trans (Nat.le_add_right _ _)))

theorem lane_apart {l : ℕ} {h : p+n ≤ m} (fit : l ≤ p) :
    Apart (Source.wires (show l ≤ m+r by omega)) (lane m r h) := by
  intro i j
  simp only [Source.wires,lane,Function.Embedding.trans_apply,Function.Embedding.coeFn_mk,
    ne_eq,Fin.ext_iff,Fin.val_castLE,Fin.val_natAdd]
  omega

theorem dst_apart {l : ℕ} {h : p+n ≤ m} {f : l ≤ m} (fit : l ≤ p) :
    Apart (dst f r) (lane m r h) := by
  intro i j
  cases i using Fin.addCases with
  | left i =>
    simp only [dst,join,Function.Embedding.coeFn_mk,Fin.addCases_left]
    exact lane_apart fit i j
  | right i =>
    simp only [dst,join,lane,Source.wires,Function.Embedding.trans_apply,Function.Embedding.coeFn_mk,
      Fin.addCases_right,ne_eq,Fin.ext_iff,Fin.val_castLE,Fin.val_natAdd]
    omega

theorem relabel {x : α → Bits r} {y : α → Bits p} {tag : α → Bits r}
    (old : r ≤ m+r) (new : p ≤ m) (space : p+r+r+k ≤ m)
    (dir : CanWrite k 1 x (fun z => Fin.append (y z) (tag z)))
    (rev : CanWrite k 1 (fun z => Fin.append (y z) (tag z)) x) :
    ∃ U : Update (m+r), U.cost ≤ 60*k + p + 4*r ∧ ∀ z,
      U.Maps (Staircase.pad old (x z)) (Fin.append (Staircase.pad new (y z)) (tag z)) := by
  let tmp := lane m r (show p+r+r ≤ m by omega)
  let temp := lane m r space
  have clean : Apart tmp temp := by
    intro i j
    simp only [tmp,temp,lane,Source.wires,Function.Embedding.trans_apply,Function.Embedding.coeFn_mk,
      ne_eq,Fin.ext_iff,Fin.val_castLE,Fin.val_natAdd]
    omega
  have ident : CanWrite 0 1 x x := CanWrite.refl.weaken (by decide)
  have xclear : Apart (Source.wires old) tmp := lane_apart (by omega)
  have xspace : Apart (Source.wires old) temp := lane_apart (by omega)
  have yclear : Apart (dst new r) tmp := dst_apart (by omega)
  have yspace : Apart (dst new r) temp := dst_apart (by omega)
  obtain ⟨U,p₁,ok₁⟩ := update xclear xspace clean (Nat.zero_le _) (Nat.zero_le _) ident ident
  obtain ⟨V,p₂,ok₂⟩ := update yclear.symm clean yspace le_rfl le_rfl dir rev
  refine ⟨.seq U V,?_,fun z => ?_⟩
  · rw [Update.cost];omega
  rw [←pad_lift,←dst_lift]
  exact ⟨_,ok₁ z,ok₂ z⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Assign
