import Fourier.PrimaryClosed

/-!
# Removing the untouched suffix before rounding

Group the ambient tableau by its path after the meeting. The two
signed words restrict independently on every copy of the smaller
prefix representation, including in coherent superpositions.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Carrier.Circuit Layout Strip
variable {N n k a c b l t : ℕ} {B : Shape (n+k)} {A : Shape n} {σ : Orientation}
  {xs ys : List ℕ} {v : Tableau B → ℂ}

theorem put_prefix (fit : a+t ≤ n) (g : GroupN t) (k : ℕ) :
    Benes.put a (fit.trans (Nat.le_add_right n k)) g =
      Prefix.embed (Benes.put a fit g) k := by
  apply Equiv.ext
  intro r
  by_cases late : n ≤ r.val
  · rw [Prefix.embed_suffix _ r late,Benes.put_outside _ _ _ (by omega)]
  let u : Fin n := ⟨r.val,by omega⟩
  rw [show r = u.castAdd k from Fin.ext rfl,Prefix.embed_cast]
  by_cases out : u.val < a ∨ a+t ≤ u.val
  · rw [Benes.put_outside _ _ (u.castAdd k) out,Benes.put_outside fit _ u out]
  let j : Fin t := ⟨u.val-a,by omega⟩
  have eq : u.val = a+j.val := (Nat.add_sub_of_le (by omega : a ≤ u.val)).symm
  apply Fin.ext
  rw [Benes.put_inside _ _ (u.castAdd k) j eq,Fin.val_castAdd,Benes.put_inside fit _ u j eq]

def slice (r : Prefix.Path A k B) (v : Tableau B → ℂ) (T : Tableau A) := v (r.attach T)

theorem slice_action (r : Prefix.Path A k B) (v : Tableau B → ℂ)
    (fit : a+t ≤ n) (g : GroupN t) :
    slice r (young B (Benes.put a (fit.trans (Nat.le_add_right n k)) g) v) =
      young A (Benes.put a fit g) (slice r v) := by
  rw [put_prefix]
  funext T
  exact Prefix.amplitude v r T _

theorem Chain.slice (r : Prefix.Path A k B) (h : Chain (young B) σ v a xs c) (fit : c ≤ n) :
    Chain (young A) σ (Primary.slice r v) a xs c := by
  induction h with
  | nil => exact .nil _
  | @cons a t xs c head tail ih =>
    have le : a+t ≤ n := (Nat.le_add_right _ xs.sum).trans (tail.sum.le.trans fit)
    obtain ⟨_,sig⟩ := head
    refine .cons ⟨le,fun g => ?_⟩ (ih fit)
    rw [← slice_action,sig]
    rfl

def trimPlan (P : Plan N) (fit : P.c ≤ n) : Plan n :=
  ⟨P.a,P.b,P.c,P.ab,P.bc,fit⟩

theorem slice_plan (r : Prefix.Path A k B) (P : Plan (n+k)) (fit : P.c ≤ n)
    (v : Tableau B → ℂ) :
    slice r (young B P.perm v) = young A (trimPlan P fit).perm (slice r v) :=
  slice_action r v (Benes.width_fit (trimPlan P fit)) _

def onPrefix (B : Shape (n+k)) (P : Plan (n+k)) (fit : P.c ≤ n)
    (xs ys : List ℕ) (b l : ℕ) (pos : 0 < l) (σ : Orientation) (v : Tableau B → ℂ)
    (T : Tableau B) :=
  let f := (Prefix.basis n k B).symm T
  sameBranch f.1 (trimPlan P fit) xs ys b l pos σ (slice f.2.1 v) f.2.2

theorem onPrefix_exact (P : Plan (n+k)) (fit : P.c ≤ n) (pos : 0 < l)
    (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    (h : Chain (young B) σ v P.a (xs ++ ys) P.c) :
    onPrefix B P fit xs ys b l pos σ v = young B P.perm v := by
  funext T
  obtain ⟨⟨A,r,U⟩,rfl⟩ := (Prefix.basis n k B).surjective T
  rw [onPrefix,Equiv.symm_apply_apply]
  exact congrFun ((sameBranch_exact (trimPlan P fit) pos sch x y hx hy (h.slice r fit)).trans
    (slice_plan r P fit v).symm) U

end Fourier.Primary
