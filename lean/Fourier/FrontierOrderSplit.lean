import Fourier.FrontierPlacement

/-!
# Holding the unobserved order positions fixed

For each physical row, insertion positions biject with permutations.
Replacing just the active prefix leaves both the later placements and
every other row unchanged. Swapping that prefix with an external
permutation is an involution. It permits summation over local words
with the entire exterior record held fixed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Strip Young.StripSeed Exterior StarShuffle

variable {H M h k : ℕ}
namespace Draw

theorem order_eq (u : Draw H) (v : Draw M) (h : ℕ)
    (agree : ∀ i < h, place u i = place v i) : order u h = order v h := by
  induction h with
  | zero => rfl
  | succ h ih =>
    rw [order,order,agree h (by omega),ih (fun i hi => agree i (by omega))]

theorem place_eq (u v : Draw H) (h : ℕ) (he : order u h = order v h) :
    ∀ i < h, place u i = place v i := by
  induction h with
  | zero => intro i hi; omega
  | succ h ih =>
    have eq : (place u h,order u h) = (place v h,order v h) := (split h).injective he
    intro i hi
    rcases (Nat.lt_succ_iff.mp hi).eq_or_lt with rfl | lt
    · exact congrArg Prod.fst eq
    · exact ih (congrArg Prod.snd eq) i lt

theorem card_draw (H : ℕ) : Fintype.card (Draw H) = H.factorial := by
  unfold Draw
  rw [Fintype.card_pi]
  simp only [Fintype.card_fin]
  induction H with
  | zero => simp
  | succ H ih =>
    rw [Fin.prod_univ_castSucc, Nat.factorial_succ]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih, mul_comm]

def permutation (H : ℕ) : Draw H ≃ Perm (Fin H) :=
  Equiv.ofBijective (fun u => order u H) (by
    rw [Fintype.bijective_iff_injective_and_card]
    refine ⟨?_,by rw [card_draw,Fintype.card_perm,Fintype.card_fin]⟩
    intro u v he
    funext j
    have eq := place_eq u v H he j.val j.isLt
    simpa only [place,dif_pos j.isLt] using eq)

def fill (u : Draw H) (σ : Perm (Fin h)) : Draw H :=
  fun j => if hj : j.val < h then (permutation h).symm σ ⟨j.val,hj⟩ else u j

theorem order_fill (u : Draw H) (σ : Perm (Fin h)) (fit : h ≤ H) :
    order (fill u σ) h = σ := by
  refine (order_eq (fill u σ) ((permutation h).symm σ) h ?_).trans
    ((permutation h).apply_symm_apply σ)
  intro i hi
  simp only [place,dif_pos (hi.trans_le fit),dif_pos hi,fill]

theorem fill_restore (u : Draw H) (σ : Perm (Fin h)) (fit : h ≤ H) :
    fill (fill u σ) (order u h) = u := by
  have hm : (permutation h).symm (order u h) = fun j : Fin h => u ⟨j.val,j.isLt.trans_le fit⟩ := by
    apply (permutation h).symm_apply_eq.mpr
    apply order_eq
    intro i hi
    simp only [place,dif_pos (hi.trans_le fit),dif_pos hi]
  funext j
  simp only [fill,hm]
  split <;> rfl

theorem rest_fill (u : Draw H) (σ : Perm (Fin h)) (s : Orientation) :
    rest s (fill u σ) h = rest s u h := by
  apply Finset.prod_congr rfl
  intro i hi
  obtain ⟨lo,lt⟩ := Finset.mem_Ico.mp hi
  simp only [weight,place,dif_pos lt,fill,dif_neg (not_lt.mpr lo)]

end Draw


variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r : ℕ} {c : Cell}
  (z : g.ActiveSector a c cs k) (hi : c.1 < r)

abbrev LocalPerm := Perm (Fin (g.rowSize c z.val.bits))

def replaceOrder (hi : c.1 < r) (ω : g.Orders r) (σ : LocalPerm z) : g.Orders r :=
  Function.update ω ⟨c.1,hi⟩ (Draw.fill (draw ω c.1) σ)

theorem replace_here (ω : g.Orders r) (σ : LocalPerm z) :
    draw (replaceOrder z hi ω σ) c.1 = Draw.fill (draw ω c.1) σ := by
  rw [draw, dif_pos hi, replaceOrder,Function.update_self]

theorem replace_else (ω : g.Orders r) (σ : LocalPerm z) (i : ℕ) (hne : i ≠ c.1) :
    draw (replaceOrder z hi ω σ) i = draw ω i := by
  unfold draw
  split
  next h =>
    exact Function.update_of_ne (show (⟨i,h⟩ : Fin r) ≠ ⟨c.1,hi⟩ from
      fun e => hne (congrArg Fin.val e)) _ _
  next => rfl

theorem replace_perm (ω : g.Orders r) (σ : LocalPerm z) :
    perm z (replaceOrder z hi ω σ) = σ := by
  rw [perm, replace_here]
  exact Draw.order_fill _ _ (Nat.sub_le _ _)

theorem replace_restore (ω : g.Orders r) (σ : LocalPerm z) :
    replaceOrder z hi (replaceOrder z hi ω σ) (perm z ω) = ω := by
  unfold replaceOrder
  rw [Function.update_idem]
  have he := replace_here z hi ω σ
  rw [show draw (Function.update ω ⟨c.1,hi⟩ (Draw.fill (draw ω c.1) σ)) c.1 = _ from he,
    perm,Draw.fill_restore (draw ω c.1) σ (Nat.sub_le _ _),draw,dif_pos hi,Function.update_eq_self]

def exchange (hi : c.1 < r) : g.Orders r × LocalPerm z ≃ g.Orders r × LocalPerm z :=
  (show Function.Involutive (fun v : g.Orders r × LocalPerm z =>
    (replaceOrder z hi v.1 v.2,perm z v.1)) from
    fun v => Prod.ext (replace_restore z hi v.1 v.2) (replace_perm z hi v.1 v.2)).toPerm

theorem replace_outside (step : SwapAt c a b k) (ω : g.Orders r) (σ : LocalPerm z) :
    outsideCoeff z (replaceOrder z hi ω σ) = outsideCoeff z ω := by
  rw [outsideCoeff,outsideCoeff,replace_here,Draw.rest_fill]
  congr 1
  apply Finset.prod_congr rfl
  intro i mem
  have h₁ := (Finset.mem_erase.mp mem).1
  have h₂ := (Finset.mem_erase.mp (Finset.mem_erase.mp mem).2).1
  unfold edgeWeight
  cases he : a[i]? with
  | none => rfl
  | some e =>
    cases e with
    | col j => rfl
    | row j =>
      have ne : j ≠ c.1 := fun h =>
        (step.rest_edges i (row j) h₂ h₁ he).1 (congrArg row h)
      simp only [replace_else z hi ω σ j ne]


/-- Averages over an independent permutation of the active row can be
inserted without changing the sum. No division by a sector size occurs. -/
theorem exchange_sum {E : Type*} [AddCommMonoid E] (hi : c.1 < r)
    (f : g.Orders r → E) :
    (∑ ω : g.Orders r, ∑ σ : LocalPerm z, f (replaceOrder z hi ω σ)) =
      Fintype.card (LocalPerm z) • ∑ ω, f ω := by
  have eq := Equiv.sum_comp (exchange z hi) (fun v => f v.1)
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type] at eq
  simp only [Finset.sum_const, Finset.card_univ, ← Finset.smul_sum] at eq
  exact eq

end Fourier.RectangleSchedule.Geometry
