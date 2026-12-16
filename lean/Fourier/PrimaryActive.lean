import Fourier.PrimarySector

/-!
# Every active secondary ribbon has small endpoint alphabets

After the untouched suffix has been separated, the stable active
subword runs to the end of the rounded diagram. Its starting rank
bounds the deletion distance of both endpoints at every later call.
This bound is uniform over saved copies and all intermediate paths.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut Young.Cut.Panel Young.SignedInduction Secondary Secondary.Chunks
open Contents DiagramWindow DiagramWindow.Ribbon PanelScale Layout
variable {n k N b v j : ℕ} {R ι : Type} {names : Fin (n+k) → R} {P : Plan (n+k)}

theorem active_end (F : Colors n k ι) [Fintype ι] (G : Bands names P)
    (T : F.Record names) (last : P.c = n+k) : (F.activePlan G T).c = n := by
  rw [← F.choose_record names T,F.active_plan]
  change prior _ P.c = n
  rw [last,prior,Finset.filter_true_of_mem (fun i _ => Fin.isLt _),Finset.card_univ,
    Fintype.card_fin]

theorem active_span (F : Colors n k ι) [Fintype ι] (G : Bands names P)
    (T : F.Record names) (last : P.c = n+k) (cap : P.x + P.y ≤ b) :
    n - (F.activePlan G T).a ≤ b := by
  have e := active_end F G T last
  obtain ⟨x,y⟩ := F.active_bound G T
  have := (F.activePlan G T).ab
  have := (F.activePlan G T).bc
  simp only [Plan.x,Plan.y] at x y cap
  omega

def Sparse (N b a : ℕ) (D : YoungDiagram) :=
  ∀ K : YoungDiagram, K ≤ D → a ≤ K.card → ((lengths K).card : ℝ) ≤ 3 * Z b N

theorem sparse_rounded {D A : YoungDiagram} {a : ℕ} (deep : Deep b N)
    (area : D.card ≤ N) (tip : A = rounded D (steps b N) 0)
    (span : A.card - a ≤ b) : Sparse N b a A := by
  subst A
  intro K sub late
  exact rounded_corners deep area sub ((Nat.sub_le_sub_left late _).trans span)

theorem Sparse.atCut {A : Shape n} {a i : ℕ} (h : Sparse N b a A.val) (Y : Tableau A)
    (hi : i ≤ n) (lo : a ≤ i) : ((lengths (take Y hi).1.val).card : ℝ) ≤ 3 * Z b N := by
  apply h
  · intro c hc
    have old : c ∈ Y.initial i := by rw [take_initial Y hi];exact hc
    obtain ⟨t,_,rfl⟩ := old
    exact (Y.val t).property
  · rwa [(take Y hi).1.property]

theorem Sparse.ribbon {A K D : YoungDiagram} {a : ℕ} (h : Sparse N b a A)
    (thin : Thin K D) (sub : D ≤ A) (late : a ≤ K.card) :
    (Fintype.card (Component K D) : ℝ) ≤ 3 * Z b N ∧
      ((DiagramWindow.Ribbon.Sweep.shared K D).card : ℝ) ≤ 24 * Z b N + 4 := by
  have first := h K (thin.1.trans sub) late
  have second := h D sub (late.trans (RectangleSchedule.Geometry.size_le thin.1))
  refine ⟨(Nat.cast_le.mpr (components_le K D)).trans second,?_⟩
  have u := Nat.cast_le (α := ℝ) |>.mpr (sweep_le thin)
  push_cast at u
  linarith

theorem active_sector (deep : Deep b N) (B : Shape (n+k)) (area : n+k ≤ N)
    (start : (virtualSeries B (steps b N) deep.steps_pos).cut 0 = n)
    (G : Bands names P) (last : P.c = n+k) (cap : P.x + P.y ≤ b)
    (T : ((virtualSeries B (steps b N) deep.steps_pos).colors start).Record names)
    (z : SignedInduction.Path (n+k) → ℂ) (phase : ℂ)
    (m : File (((virtualSeries B (steps b N) deep.steps_pos).colors start).activePlan G T) v j)
    (full : Full m) (s : ℕ) (prev : List Stage) (q : Slot → Bool) (ms : List Move)
    (c : Crossing) (before : List Move) :
    let V := virtualSeries B (steps b N) deep.steps_pos
    let F := V.colors start
    let x := phase • F.read names (V.seed (anchor (V.D 0)) z) T
    let y := c.before (savedShapes m full) (onLabel n) before
      (atMove (onLabel n) m full s prev q ms x)
    ∀ a, y a ≠ 0 → Sparse N b (F.activePlan G T).a a.1.val := by
  intro V F x y a h
  have tip := sector V start names z T phase m full s prev q ms c before a h
  exact sparse_rounded (D := B.val) deep (B.property.le.trans area) tip
    (by rw [a.1.property];exact active_span F G T last cap)

end Fourier.Primary
