import Fourier.ReadingPrepared

/-!
# Direct changes between successive stage orientations

One extraction and its inverse suffice for each band whose
orientation changes. The intervening transposition is an involution
on the full carrier memory. Thus a layer can change the old seeds
directly into the new seeds, without an intermediate layer of
resets. The layer commutes through an arbitrary transported copy.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Seeds
open Contents Contents.Reading Contents.Reading.Bank Carrier.Circuit

variable {n : ℕ} {I X Y : Type} {k : I → ℕ} {D : Family k X} {E : Family k Y}
  {d : Action n X} {e : Action n Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

def change (d : Action n X) (p q : Bool) : (X → ℂ) →ₗ[ℂ] X → ℂ :=
  if p = q then LinearMap.id else swapIndex d (turn n .horizontal .vertical)

theorem change_across (law : Law d) (h : Across d e L) (p q : Bool) (v : X → ℂ) :
    change e p q (L v) = L (change d p q v) := by
  unfold change
  split
  · rfl
  · exact h.swap_eq law _ _

theorem change_change (law : Law d) (p q : Bool) (v : X → ℂ) :
    change d p q (change d false p v) = change d false q v := by
  have inv : Carrier.Circuit.reverse (turn n .horizontal .vertical) =
      turn n .horizontal .vertical := rfl
  cases p <;> cases q <;> simp only [change,if_pos,if_neg,Bool.false_eq_true,
    Bool.true_eq_false,not_false_eq_true,LinearMap.id_apply]
  have eq := unswap law (turn n .horizontal .vertical) v
  rwa [inv] at eq

def layer (D : Family k X) (p q : I → Bool) : List I → (X → ℂ) →ₗ[ℂ] X → ℂ
  | [] => LinearMap.id
  | i :: is => (layer D p q is).comp (change (D i) (p i) (q i))

def load (D : Family k X) (q : I → Bool) (is : List I) := layer D (fun _ => false) q is

variable (law : ∀ i, Law (D i)) (ind : Independent D)

include law in
theorem layer_across (is : List I) (c : ∀ i ∈ is, Across (D i) (E i) L)
    (p q : I → Bool) (v : X → ℂ) :
    layer E p q is (L v) = L (layer D p q is v) := by
  induction is generalizing v with
  | nil => rfl
  | cons i is ih =>
    rw [layer,layer,LinearMap.comp_apply,LinearMap.comp_apply,
      change_across (law i) (c i List.mem_cons_self),
      ih (fun j hj => c j (List.mem_cons_of_mem i hj))]

include law ind in
theorem separate {i j : I} (ne : i ≠ j) (p q : Bool) :
    Across (D i) (D i) (change (D j) p q) :=
  fun g v => (change_across (law j) (L := (D i g).toLinearMap) (ind i j ne g) p q v).symm

include law ind in
theorem layer_changes (is : List I) (nd : is.Nodup) (p q : I → Bool) (v : X → ℂ) :
    layer D p q is (load D p is v) = load D q is v := by
  induction is generalizing v with
  | nil => rfl
  | cons i is ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    have c := layer_across law is (E := D) (L := change (D i) (p i) (q i))
      (fun j hj => separate law ind (i := j) (j := i) (fun e => fresh (e ▸ hj)) _ _) (fun _ => false) p
    unfold load at ih ⊢
    simp only [layer,LinearMap.comp_apply]
    rw [← c,change_change (law i),ih nd]

theorem layer_same (D : Family k X) (p : I → Bool) (is : List I) (v : X → ℂ) :
    layer D p p is v = v := by
  induction is with
  | nil => rfl
  | cons i is ih => simpa [layer,change] using ih

theorem load_false (D : Family k X) (is : List I) (v : X → ℂ) :
    load D (fun _ => false) is v = v := layer_same _ _ _ _

end Fourier.Secondary.Seeds
