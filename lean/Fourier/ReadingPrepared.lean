import Fourier.ReadingBank

/-!
# Simultaneous seeds for all stored chunks

After the once-per-axis saves, every branch has a copy for each
participating chunk, including when later saves have changed its
multiplicity coordinates. No chunk is saved again during the sweep.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading.Bank
open Young Strip Layout Carrier.Circuit

variable {I X Y : Type} {k : I → ℕ} {D : Family k X} {E : Family k Y}
    {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

def Independent (D : Family k X) : Prop :=
  ∀ i j, i ≠ j → ∀ p q v, D j q (D i p v) = D i p (D j q v)

def Prepared (b : ℕ) {n : ℕ} (d : Action n X) (a : Memory n) (v : X → ℂ) : Prop :=
  match a with
  | none => v = 0
  | some r => ∃ J : Tableau r.1 → X → ℂ, Intertwines d J ∧ v = J (index r.1 b)

variable {b n : ℕ} {d : Action n X} {e : Action n Y}

theorem Prepared.map {a : Memory n} {v : X → ℂ} (h : Prepared b d a v)
    (across : Across d e L) : Prepared b e a (L v) := by
  cases a with
  | none =>
    change v = 0 at h
    rw [h]; exact map_zero L
  | some a =>
    obtain ⟨J,c,rfl⟩ := h
    exact ⟨L ∘ J,carry L c (fun g i => across g (J i)),rfl⟩

theorem prepared_save (b : ℕ) (law : Law d) (a : Memory n) (v : X → ℂ) :
    Prepared b d a (saved d (fun A => index A b) v a) := by
  cases a with
  | none => exact saved_none d _ _ law
  | some r =>
    let T : (X → ℂ) →ₗ[ℂ] X → ℂ := scale r.1 • LinearMap.id
    have c : Across d d T := fun g z => (d g).map_smul _ _
    exact ⟨T ∘ orbit d v r.2,carry T (orbit_copy d v law r.2) (fun g i => c g _),
      saved_at d _ _ law r⟩

def select (b : ℕ) (d : Action n X) (a : Memory n) :=
  (forget a).comp (saved d (fun A => index A b))

theorem separate (b : ℕ) (law : ∀ i, Law (D i)) (ind : Independent D)
    (i j : I) (ne : i ≠ j) (a : Memory (k j)) :
    Across (D i) (D i) (select b (D j) a) := by
  intro g v
  exact (saved_across (law j) (L := (D i g).toLinearMap)
    (ind i j ne g) (fun A => index A b) v a).symm

theorem store_prepared (b : ℕ) (law : ∀ i, Law (D i)) (ind : Independent D)
    (ids : List I) (nd : ids.Nodup) (v : X → ℂ)
    (m : MemoryFile k) (i : I) (hi : i ∈ ids) :
    Prepared b (D i) (m i) (store b D ids v m) := by
  induction ids generalizing m with
  | nil => simp at hi
  | cons j ids ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    rw [store_cons b D j ids fresh]
    by_cases ne : i = j
    · subst i
      exact prepared_save _ (law j) _ _
    have h := ih nd (Function.update m j none) ((List.mem_cons.mp hi).resolve_left ne)
    rw [Function.update_of_ne ne] at h
    exact h.map (separate b law ind i j ne (m j))

theorem prepared_signed (sch : Schedule b) (fit : n ≤ w b) {v : X → ℂ}
    (a : Index n) (h : Prepared b d (some a) v) (s : Orientation) (j : Fin (t b)) :
    Signed d a.1 s j (start d (fun _ => s) (bandTags j) (some a) v) := by
  obtain ⟨J,c,rfl⟩ := h
  rw [start]
  intro r i g
  exact send_character a.1 sch fit c s j r i g

end Fourier.Contents.Reading.Bank
