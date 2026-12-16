import Fourier.SecondaryLayers

/-!
# Seed characters through an oriented stage

On a prepared copy the orientation change writes the actual reading
seed. This holds for each band in the presence of all the other
simultaneous changes, and through every prefix of the stage's
permutation. Hence the two bands still have their signed run
characters when the mixed exchange is reached.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Seeds
open Young Contents Contents.Reading Contents.Reading.Bank Carrier.Circuit Strip

variable {I X Y : Type} {n : ℕ} {k : I → ℕ} {D : Family k X} {E : Family k Y}
  {d : Action n X} {e : Action n Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}
  {z : X → ℂ} {μ : Shape n} {p : Bool}

def orient (p : Bool) : Orientation := if p then .vertical else .horizontal

def Seeded (d : Action n X) (μ : Shape n) (p : Bool) (z : X → ℂ) : Prop :=
  ∃ J : Tableau μ → X → ℂ, Intertwines d J ∧ z = J (seed (orient p) μ)

theorem Seeded.map (h : Seeded d μ p z) (c : Across d e L) : Seeded e μ p (L z) := by
  obtain ⟨J,f,rfl⟩ := h
  exact ⟨L ∘ J,carry L f (fun g i => c g (J i)),rfl⟩

theorem Seeded.set (h : Seeded d μ false z) (b : Bool) :
    Seeded d μ b (change d false b z) := by
  obtain ⟨J,f,rfl⟩ := h
  refine ⟨J,f,?_⟩
  cases b
  · rfl
  · rw [change,if_neg (by decide),swap_copy f]
    simp [turn,orient]

theorem Seeded.character (h : Seeded d μ p z) (i : ℕ) (g : GroupN (length (orient p) μ.val i)) :
    d ((Reading.run (orient p) μ i).embed g) z = ((orient p).character g : ℂ) • z := by
  obtain ⟨J,f,rfl⟩ := h
  exact character_any f _ _ _

variable (law : ∀ i, Law (D i)) (ind : Independent D)

include law ind in
theorem unaffected {i : I} {is : List I} (absent : i ∉ is) (p q : I → Bool) :
    Across (D i) (D i) (layer D p q is) := by
  intro g v
  have c : ∀ j ∈ is, Across (D j) (D j) (D i g).toLinearMap :=
    fun j hj => ind i j (fun e => absent (e.symm ▸ hj)) g
  exact (layer_across law is c p q v).symm

include law ind in
theorem prepared (q : I → Bool) {is : List I} (nd : is.Nodup) {i : I} (hi : i ∈ is)
    {A : Shape (k i)} (h : Seeded (D i) A false z) :
    Seeded (D i) A (q i) (load D q is z) := by
  induction is generalizing z with
  | nil => contradiction
  | cons j is ih =>
    obtain ⟨absent,nd⟩ := List.nodup_cons.mp nd
    rw [load,layer,LinearMap.comp_apply]
    by_cases e : i = j
    · subst j
      exact (h.set _).map (unaffected law ind absent _ _)
    · exact ih nd ((List.mem_cons.mp hi).resolve_left e)
        (h.map (separate law ind e _ _))

end Fourier.Secondary.Seeds

namespace Fourier.Secondary
open Young Contents Contents.Reading.Bank Carrier.Circuit Seeds

variable {N a : ℕ} {w : Slot → ℕ} {x : Slot} {xs ys : List Slot} {ms : List Move}
  {X : Type} {D : Action N X} {z : X → ℂ}

theorem Trace.prepared (t : Trace xs ms ys) (law : Law D) (nd : xs.Nodup)
    (fit : a + width w xs ≤ N) {ids : List Slot} (uni : ids.Nodup)
    (hx : x ∈ ids) (q : Slot → Bool) {μ : Shape (w x)}
    (h : Seeded (carriers D a w xs x) μ false z) :
    Seeded (carriers D a w ys x) μ (q x)
      (D (run N w a ms).perm (load (carriers D a w xs) q ids z)) :=
  (Seeds.prepared (carriers_law law _ _ _) (independent law fit) q uni hx h).map
    (t.across (t.perm.nodup_iff.mp nd) fit law x)

end Fourier.Secondary
