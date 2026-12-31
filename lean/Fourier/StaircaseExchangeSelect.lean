import Fourier.StaircaseWeightBank
import Fourier.StaircaseExchangeStages

/-!
# A ranked turn of one block inside an entangled bank

Commuting all independent saves past the selected save gives one
vector at its input that works for both seed choices. Thus the
ranked pivot can run after an arbitrary transport of the selected
band intervals, without re-saving any other block.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Contents Carrier.Circuit Contents.Reading.Bank
open Bands.Bank (Directions saveAll)

variable {X I : Type} {k : I → ℕ} {D : Family k X}
    {is : List I} {i : I} {w : ℕ} {d e : Directions I}

theorem save_congr (agree : ∀ a ∈ is, d a = e a) (w : ℕ) (v : X → ℂ) (m : MemoryFile k) :
    saveAll w D d is v m = saveAll w D e is v m := by
  induction is generalizing m with
  | nil => rfl
  | cons a is ih =>
    simp only [saveAll,agree a List.mem_cons_self,ih (fun j hj => agree j (List.mem_cons_of_mem _ hj))]

theorem selected_save (law : ∀ i, Law (D i)) (ind : Independent D)
    (nd : is.Nodup) (hi : i ∈ is) (d : Directions I) (w : ℕ) (v : X → ℂ) (m : MemoryFile k) :
    ∃ u : X → ℂ, ∀ e : Directions I, (∀ j, j ≠ i → e j = d j) →
      saveAll w D e is v m = saved (D i) (Bands.seeds w (e i)) u (m i) := by
  induction is generalizing m with
  | nil => contradiction
  | cons a is ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    by_cases eq : i = a
    · subst a
      refine ⟨saveAll w D d is v (Function.update m i none),fun e same => ?_⟩
      simp only [saveAll,save_congr (d := e) (e := d) (is := is)
        (fun j mem => same j (fun eq => fresh (eq ▸ mem)))]
    obtain ⟨u,hu⟩ := ih nd ((List.mem_cons.mp hi).resolve_left eq) (Function.update m a none)
    have c := Bands.Bank.select_across (w := w) d law ind eq m
    refine ⟨Bands.Bank.select w D d a m u,fun e same => ?_⟩
    simp only [saveAll,hu e same,Function.update_of_ne eq,same a (Ne.symm eq),
      Reading.saved_across (law i) c]
    rfl

theorem rewrite_seed {n : ℕ} {d : Action n X} (law : Law d)
    (s : ∀ A : Shape n, Tableau A) (a : Index n) (v : X → ℂ) :
    ∃ J : Tableau a.1 → X → ℂ, Intertwines d J ∧ saved d s v (some a) = J (s a.1) := by
  let T : (X → ℂ) →ₗ[ℂ] X → ℂ := scale a.1 • LinearMap.id
  have c : Across d d T := fun g z => (d g).map_smul _ _
  exact ⟨T ∘ orbit d v a.2,carry T (orbit_copy d v law a.2) (fun g i => c g _),
    saved_at d _ _ law a⟩

theorem selected_turn {L : (X → ℂ) →ₗ[ℂ] X → ℂ} {E : Bands.CutActions (k i) X}
    (law : ∀ i, Law (D i)) (ind : Independent D)
    (nd : is.Nodup) (hi : i ∈ is) (size : k i ≤ w)
    (same : ∀ j, j ≠ i → e j = d j) (v : X → ℂ) (m : MemoryFile k)
    (site : Bands.Selected w (D i) E L (m i)) :
    Bands.pivot (d i) (e i) w E (fun _ => L (saveAll w D d is v m)) (m i) =
      L (saveAll w D e is v m) := by
  obtain ⟨u,hu⟩ := selected_save law ind nd hi d w v m
  rw [hu d (fun _ _ => rfl),hu e same]
  have h := Bands.pivot_at (d i) (e i) size (law i) u _ site
  generalize m i = a at h ⊢
  cases a <;> exact h

end Fourier.Staircase.Exchange
