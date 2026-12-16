import Fourier.SingletonCarrierRows

/-!
# Reflection of a completed singleton frontier

Inversion of the input permutation exchanges the two tableau indices.
At the completed geometric cut this reverses the entire diagram string.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Contents Young Strip

variable {n m k i : ℕ} {s : Orientation}

def reverseLabel (l : Label m) : Label m := ⟨l.1,l.2.2,l.2.1⟩

def reflect (s : Orientation) (n : ℕ) : State s n n ≃ State s n n :=
  ((coordinates s le_rfl).trans
    (Equiv.prodCongr (Equiv.refl _) (show Label ((grid s).rank n) ≃ Label ((grid s).rank n) from
      ⟨reverseLabel,reverseLabel,fun _ => rfl,fun _ => rfl⟩))).trans (coordinates s le_rfl).symm

theorem reflect_word (X : State s n n) : word (reflect s n X) = reverseLabel (word X) := by
  let e := coordinates s (le_refl n)
  exact congrArg Prod.snd (e.apply_symm_apply (mask le_rfl X,reverseLabel (word X)))

theorem reflect_mask (X : State s n n) : mask le_rfl (reflect s n X) = mask le_rfl X := by
  let e := coordinates s (le_refl n)
  exact congrArg Prod.fst (e.apply_symm_apply (mask le_rfl X,reverseLabel (word X)))

theorem reflect_twice (X : State s n n) : reflect s n (reflect s n X) = X := by
  apply raw_injective (le_refl n)
  rw [raw,raw,reflect_word,reflect_word,reflect_mask,reflect_mask]
  rfl

theorem full_row_cut (X : State s n n) (hi : i ≤ n) : rowCut X i = i := by
  induction i with
  | zero =>
    rw [rowCut,Nat.sub_zero,seam_empty X rfl (n+n) le_rfl]
    rfl
  | succ i ih =>
    have h := (X.link _ _ (seam_row n n hi)).2
    rw [show n-(i+1)+n+1 = n-i+n by omega] at h
    have empty : hits X.bits (Edge.row i) = 0 := by
      simp [hits,pending,remainingColumns]
    rw [empty,Nat.add_zero] at h
    exact h.trans (congrArg (· + 1) (ih (by omega)))

theorem reflect_shape (X : State s n n) (hi : i ≤ n+n) :
    (reflect s n X).shape i = X.shape (n+n-i) := by
  by_cases h : i ≤ n
  · rw [← col_path _ h,show n+n-i = n-i+n by omega,← row_path X h,
      full_row_cut X h,reflect_word]
    rfl
  · let t := n+n-i
    have ht : t ≤ n := by unfold t;omega
    have he : i = n-t+n := by unfold t; omega
    change (reflect s n X).shape i = X.shape t
    conv_lhs => rw [he,← row_path _ ht,full_row_cut _ ht,reflect_word]
    rw [← col_path X ht]
    rfl

theorem front_inv (e : k = 0) (x : GroupN (m+k) → ℂ) (a : Young.Cut.Mask m k) (l : Label m) :
    Young.Cut.front m k (fun p => x p⁻¹) a l =
      Young.Cut.front m k x a (reverseLabel l) := by
  subst k
  obtain ⟨A,P,Q⟩ := l
  change fourier m (fun p => x p⁻¹) ⟨A,P,Q⟩ = fourier m x ⟨A,Q,P⟩
  rw [fourier_apply,fourier_apply,← Equiv.sum_comp (Equiv.inv (GroupN m))]
  simp only [Equiv.inv_apply,inv_inv,(representation _).inv,Matrix.transpose_apply]

theorem cut_reflection (s : Orientation) (x : GroupN n → ℂ) (X : State s n n) :
    cutMap s (seam_ready n le_rfl) x (reflect s n X) =
      cutMap s (seam_ready n le_rfl) (fun p => x p⁻¹) X := by
  rw [cutMap_eq s le_rfl,cutMap_eq s le_rfl,atCut_seam,atCut_seam,
    partial_at,partial_at,reflect_word,reflect_mask]
  have h : (fun p => x p⁻¹) ∘ retype s (le_refl n) =
      (fun u => (x ∘ retype s (le_refl n)) u⁻¹) := by
    have aux {N : ℕ} (e : N = n) (u : GroupN N) :
        (Equiv.cast (congrArg GroupN e) u)⁻¹ = Equiv.cast (congrArg GroupN e) u⁻¹ := by
      subst N; rfl
    exact funext fun u => congrArg x (aux (total_rank s le_rfl) u)
  rw [h,front_inv (rest_end (grid s) n)]

theorem Slots.column_reflected (A : Slots n k) (s : Orientation) (g : GroupN k)
    (v : State s n n → ℂ) (X : State s n n) :
    A.carrier .columns s (seam_ready n le_rfl) g v X =
      A.carrier .rows s (seam_ready n le_rfl) g (v ∘ reflect s n) (reflect s n X) := by
  obtain ⟨x,rfl⟩ := (cutMap s (seam_ready n (le_refl n))).surjective v
  have he : cutMap s (seam_ready n le_rfl) x ∘ reflect s n =
      cutMap s (seam_ready n le_rfl) (fun p => x p⁻¹) := funext (cut_reflection s x)
  rw [he,Slots.carrier_at,Slots.carrier_at,cut_reflection]
  simp only [Axis.translate_row,Axis.translate_col,mul_inv_rev,inv_inv]

namespace Slots
variable (A : Slots n k) (s : Orientation) (g : GroupN k)

/-- The completed-column band has no pending hits. Its kernel reads
the increasing column word, the reflection of the row convention. -/
def columnKernel : BandKernel where
  lo := A.offset
  hi := A.offset + k
  rename := Equiv.refl _
  weight G F := (A.rowBand s (le_refl n) g).kernel.weight
    (fun i => if i ≤ n+n then G (n+n-i) else ⊥)
    (fun i => if i ≤ n+n then F (n+n-i) else ⊥)

theorem column_view (X : State s n n) :
    (A.rowBand s le_rfl g).kernel.view (reflect s n X).shape =
    (fun i => if i ≤ n+n then (A.columnKernel s g).view X.shape (n+n-i) else ⊥) := by
  funext t
  have fit := A.fit
  simp only [BandKernel.view,RowBand.kernel,rowBand,columnKernel]
  by_cases he : t ≤ n+n
  · rw [if_pos he,reflect_shape X he]
    split_ifs <;> first | rfl | omega
  · rw [if_neg he,if_neg (by omega)]

theorem column_agree (X Y : State s n n) :
    (A.columnKernel s g).Agree X Y ↔
      (A.rowBand s le_rfl g).kernel.Agree (reflect s n X) (reflect s n Y) := by
  have z (X : State s n n) (c : RectangleSchedule.Cell) : booked X.bits c = 0 := by
    simp [booked,remainingColumns]
  have fit := A.fit
  constructor
  · intro hx
    refine ⟨fun i j => (z _ _).trans (z _ _).symm,?_⟩
    intro t ht
    by_cases h : t ≤ n+n
    · rw [reflect_shape X h,reflect_shape Y h]
      apply hx.shape
      simp only [BandKernel.exterior,columnKernel,RowBand.kernel,rowBand] at ht ⊢
      omega
    · rw [seam_empty _ rfl t (by omega),seam_empty _ rfl t (by omega)]
  · intro hx
    refine ⟨fun i j => (z _ _).trans (z _ _).symm,?_⟩
    intro t ht
    by_cases h : t ≤ n+n
    · have e : (A.rowBand s le_rfl g).kernel.exterior (n+n-t) := by
        simp only [BandKernel.exterior,columnKernel,RowBand.kernel,rowBand] at ht ⊢
        omega
      have he := hx.shape _ e
      rw [reflect_shape _ (by omega),reflect_shape _ (by omega),Nat.sub_sub_self h] at he
      exact he
    · rw [seam_empty _ rfl t (by omega),seam_empty _ rfl t (by omega)]

theorem column_entry (X Y : State s n n) :
    (A.columnKernel s g).coeff Y X =
      (A.rowBand s le_rfl g).kernel.coeff (reflect s n Y) (reflect s n X) := by
  rw [BandKernel.coeff,BandKernel.coeff,A.column_agree s g,
    A.column_view s g,A.column_view s g]
  split <;> rfl

theorem column_full (v : State s n n → ℂ) :
    A.carrier .columns s (seam_ready n le_rfl) g v = (A.columnKernel s g).act v := by
  funext X
  rw [column_reflected,A.row_straight s le_rfl,BandKernel.act,BandKernel.act,
    ← Equiv.sum_comp (reflect s n)]
  simp only [Function.comp_apply,reflect_twice,column_entry]

end Slots
end Fourier.RectangleSchedule.UnitGrid
