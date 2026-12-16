import Fourier.PrimarySlotsTest

/-!
# Reconstructing column placements from active cuts

The old prefix, row-boundary tests and increasing active slots suffice
to recover every one-star placement. Empty rows and a single hit in
a row of length one need no special padding.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip.Placement
variable {k h : ℕ}

theorem realize (step : h = k ∨ h = k+1) (f : Fin k → Fin h) (inc : StrictMono f) :
    ∃ u : Placement k h, ∀ i, u.slot i = f i := by
  rcases step with rfl|rfl
  · exact ⟨plain,fun i => le_antisymm (inc.id_le i) (inc.le_id i)⟩
  have fail : ¬Function.Surjective f := by
    intro h
    have e := Fintype.card_le_of_surjective f h
    simp at e
  unfold Function.Surjective at fail
  push Not at fail
  obtain ⟨t,off⟩ := fail
  choose a eq using fun i => Fin.exists_succAbove_eq (off i)
  have mono : StrictMono a := by
    intro i j ij
    apply (Fin.strictMono_succAbove t).lt_iff_lt.mp
    rw [eq,eq]
    exact inc ij
  refine ⟨star t,fun i => ?_⟩
  exact (congrArg t.succAbove (le_antisymm (mono.id_le i) (mono.le_id i))).trans (eq i)

end Fourier.DiagramWindow.InputStrip.Placement

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.Cut Young.SignedInduction DiagramWindow InputStrip Edge
variable {g : Geometry} {i j q r : ℕ}
    (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

structure Pattern (i : ℕ) (f : ℕ → ℕ) : Prop where
  fixed : ∀ t < (x.old 0).card, f t = t
  increasing : ∀ a b, a < b → b < (x.old i).card → f a < f b
  cut : ∀ l ≤ i, ∀ t < (x.old i).card, f t < x.count l ↔ t < (x.old l).card

theorem Pattern.init {f : ℕ → ℕ} (hi : i < r) (h : x.Pattern (i+1) f) : x.Pattern i f := by
  have le := x.old_mono (Nat.le_succ i) hi
  exact ⟨h.fixed,fun a b ab up => h.increasing _ _ ab (up.trans_le le),
    fun l lo t ht => h.cut _ (by omega) _ (ht.trans_le le)⟩

theorem Pattern.step {f : ℕ → ℕ} (hi : i < r) (h : x.Pattern (i+1) f) :
    ∃ u : Placement (x.oldLength i) (x.active i),
      ∀ a, x.count i + (u.slot a).val = f ((x.old i).card + a.val) := by
  have size := x.oldLen hi
  have bound (a : Fin (x.oldLength i)) :
      x.count i ≤ f ((x.old i).card + a.val) ∧
        f ((x.old i).card + a.val) < x.count i + x.active i := by
    have ht : (x.old i).card + a.val < (x.old (i+1)).card := by omega
    exact ⟨not_lt.mp (mt (h.cut i (by omega) _ ht).mp (by omega)),
      (h.cut (i+1) le_rfl _ ht).mpr ht⟩
  let p : Fin (x.oldLength i) → Fin (x.active i) := fun a =>
    ⟨f ((x.old i).card + a.val) - x.count i,by have := bound a;omega⟩
  have inc : StrictMono p := by
    intro a b ab
    have := h.increasing ((x.old i).card + a.val) ((x.old i).card + b.val) (by omega) (by omega)
    have := bound a
    change (_ - x.count i : ℕ) < _ - x.count i
    omega
  obtain ⟨u,e⟩ := Placement.realize (x.hit hi) p inc
  exact ⟨u,fun a => by rw [e];exact Nat.add_sub_of_le (bound a).1⟩

theorem stage_recover (hi : i ≤ r) (f : ℕ → ℕ) (h : x.Pattern i f) :
    ∃ z : (x.stage s hj i hi).Index,
      ∀ t < (x.old i).card, image ((x.stage s hj i hi).perm z) t = f t := by
  induction i with
  | zero =>
    refine ⟨(),fun t ht => ?_⟩
    change image (1 : GroupN x.live.card) t = _
    rw [image_id,h.fixed t ht];rfl
  | succ i ih =>
    obtain ⟨z,e⟩ := ih (Nat.le_of_lt hi) (h.init x hi)
    obtain ⟨u,hu⟩ := h.step x hi
    refine ⟨(z,u),?_⟩
    intro t ht
    let p := (x.stage s hj i (Nat.le_of_lt hi)).perm z
    change image (Placement.run (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) p u) t = _
    by_cases lo : t < (x.old i).card
    · rw [run_prior _ _ _ _ lo]; exact e t lo
    have fitt := x.fit hj hi
    have size := x.oldLen hi
    let a : Fin (x.oldLength i) := ⟨t-(x.old i).card,by omega⟩
    let b : Fin (x.count i + x.active i) := ⟨t,ht.trans_le fitt⟩
    have et : t = (x.old i).card + a.val := (Nat.add_sub_of_le (not_lt.mp lo)).symm
    have he := Placement.old_image (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) p u a b et
    exact (image_at _ b).trans ((congrArg Fin.val he).trans ((hu a).trans (congrArg f et.symm)))

end Fourier.RectangleSchedule.Geometry.ColumnStart
