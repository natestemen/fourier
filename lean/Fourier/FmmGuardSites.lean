import Fourier.FmmGuard

/-!
# Failure markers agree exactly with the two sparse samplers

An inactive raw source is always rejected. On a live source a marker
is set iff the corresponding packet has zero real norm. This holds even
for unused descriptor addresses.
-/

namespace Fourier.Fmm.Guard
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect.Bank

variable {n k h d b g : ℕ} {G : Guard n k h d b g}
  {Y : Type*} [Fintype Y] {label : Y ↪ Bits (d+1)} {mass : Y → ℕ}
  {x : Bits n} {pos : Y ↪ Fin (2^h)} {i : Fin (2^h)}
  (p : G.sources.Packed x pos label mass)

include p in
theorem found {y : Y} (hit : G.targets.tape.values x ∘ G.targets.request i = label y) :
    G.lookup.result.number x (Gather.ask i) = mass y := by
  let e := oneCash_ge g h d b k
  exact (p.preserve e G.roots.tape G.also).found (fun j => lift e ∘ G.targets.request j) i y
    (Eq.trans (funext fun j => G.keeps.use e x _) hit)

include p in
theorem invalid (hz : G.targets.tape.values x G.targets.z = false)
    (miss : ∀ y, G.targets.tape.values x ∘ G.targets.request i ≠ label y) :
    G.marker x i = true := by
  let e := oneCash_ge g h d b k
  have z : G.lookup.result.number x (Gather.ask i) = 0 :=
    (p.preserve e G.roots.tape G.also).absent (fun j => lift e ∘ G.targets.request j) i
      (fun y he => miss y (Eq.trans (funext fun j => (G.keeps.use e x _).symm) he))
  rw [G.marker_eq x hz,z]
  simp [Mark.failed]

section
variable {a : Plan} {D : Guard n k h a.d a.R g} {Z : Type*} [Fintype Z]
    {T : Tree n (a.d+1) Z} {tab : Tree.Table a T}

private theorem tall {B : Rect.Bank n k h a.d a.R} {side : Bool}
    {addr : Fin (2^h) → Word g (n+k)}
    (hz : B.tape.values x B.z = false)
    (ok : (B.controls side addr i).ValidAt tab x) (j : Fin (a.d+1)) :
    value (fun u => (B.run side (j.val+1) addr).bits x (i.val,u)) = tab.total j x := by
  have hh := ((B.both_keeps side addr j).use (twoCash_ge g h a.d a.R k) x _).trans hz
  have eq := ok.total j
  simp only [Rect.Bank.controls] at eq
  refine Eq.trans ?_ eq
  symm
  exact (Operands.pad_read _ _ _ _ _ hh).trans (B.parent_read side addr j x i)

theorem valid (hz : D.targets.tape.values x D.targets.z = false)
    (found : 0 < D.lookup.result.number x (Gather.ask i))
    (ok : (D.targets.controls D.side D.addr i).ValidAt tab x) :
    D.marker x i = true ↔ T.mass (a.d+1) x = 0 := by
  let j := Fin.last a.d
  have correct : value (fun u =>
      (D.targets.run D.side (a.d+1) D.addr).bits x (i.val,u)) = tab.total j x := tall hz ok j
  rw [D.marker_eq x hz,correct,Mark.failed]
  have root := tab.root_positive x j rfl
  simp only [decide_eq_true found,Bool.and_true,Bool.not_eq_true',decide_eq_false_iff_not,root]
  rw [not_lt]
  exact ⟨fun e => le_antisymm e (T.mass_nonneg _ _), Eq.le⟩

end

noncomputable section
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y) {D : Guard n k h a.d a.R g}
  {r : X ↪ Fin (2^h)} {c : Option Y ↪ Fin (2^h)} {u : Fin (2^h)} {s : Fin a.J}

theorem row_marker {j : Option Y} {q : Query a n (a.d+1) X (Option Y)}
    (side : D.side = true) (lab : q.label = S.rowLabel)
    (rows : D.targets.Packed x r S.rowLabel S.rowWord)
    (cols : D.sources.Packed x c S.colLabel S.colWord)
    (query : D.targets.tape.values x ∘ D.targets.request u = S.colLabel j)
    (future : D.targets.tape.values x ∘ D.targets.future u = x ∘ q.wire)
    (slot : read D.targets.tape (D.addr u) x = s.val) (hit : q.key x = some (s,j)) :
    D.marker x u = true ↔ Packet.mass (S.geom.row s j) = 0 := by
  have ready := S.row_controls lab rows query future slot hit
  rw [←side] at ready
  have eq := valid rows.zero (by rw [found cols query]; exact S.col_positive j) ready
  rw [Tree.root] at eq
  simpa only [Strict.rowTree,hit] using eq

theorem col_marker {i : X} {q : Query a n (a.d+1) (Option Y) X}
    (side : D.side = false) (lab : q.label = S.colLabel)
    (cols : D.targets.Packed x c S.colLabel S.colWord)
    (rows : D.sources.Packed x r S.rowLabel S.rowWord)
    (query : D.targets.tape.values x ∘ D.targets.request u = S.rowLabel i)
    (future : D.targets.tape.values x ∘ D.targets.future u = x ∘ q.wire)
    (slot : read D.targets.tape (D.addr u) x = s.val) (hit : q.key x = some (s,i)) :
    D.marker x u = true ↔ Packet.mass (S.geom.col s i) = 0 := by
  have ready := S.col_controls lab cols query future slot hit
  rw [←side] at ready
  have eq := valid cols.zero (by rw [found rows query]; exact S.row_positive i) ready
  rw [Tree.root] at eq
  simpa only [Strict.colTree,hit] using eq

end
end Fourier.Fmm.Guard
