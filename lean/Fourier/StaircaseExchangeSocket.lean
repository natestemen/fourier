import Fourier.StaircaseExchangeBankWires

/-!
# Building the oracle wiring from the reserved scratch bank

Inputs are all wires outside the destination and scratch bank, in
increasing physical order. This includes the bypass references and
the row activation. The selector and the old computation reuse the
same bank, including their inverse passes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Mux
open CliffordT Prefix

private def combine {a b z : ℕ} (l : Fin a ↪ Fin z) (r : Fin b ↪ Fin z)
    (ne : ∀ i j, l i ≠ r j) : Fin (a+b) ↪ Fin z where
  toFun := Fin.append l r
  inj' := by
    intro i j h
    cases i using Fin.addCases <;> cases j using Fin.addCases <;>
      simp only [Fin.append_left,Fin.append_right] at h
    · exact congrArg _ (l.injective h)
    · exact (ne _ _ h).elim
    · exact (ne _ _ h.symm).elim
    · exact congrArg _ (r.injective h)

private theorem combL {a b z : ℕ} (l : Fin a ↪ Fin z) (r : Fin b ↪ Fin z)
    (ne : ∀ i j, l i ≠ r j) (i : Fin a) : combine l r ne (i.castAdd b) = l i :=
  Fin.append_left _ _ _

private theorem combR {a b z : ℕ} (l : Fin a ↪ Fin z) (r : Fin b ↪ Fin z)
    (ne : ∀ i j, l i ≠ r j) (i : Fin b) : combine l r ne (Fin.natAdd a i) = r i :=
  Fin.append_right _ _ _

variable {m n c q d w k : ℕ}
    (dst : Fin k ↪ Fin (full m n c q d w))

def Free (i : Fin (full m n c q d w)) :=
  (∀ j, i ≠ dst j) ∧ ∀ j, i ≠ aux m n c q d w j

def inputs := Finset.univ.filter (Free dst)

def readWire : Fin (inputs dst).card ↪ Fin (full m n c q d w) where
  toFun i := ((inputs dst).orderIsoOfFin rfl i).val
  inj' _ _ h := ((inputs dst).orderIsoOfFin rfl).injective (Subtype.ext h)

theorem free_read (i) : Free dst (readWire dst i) :=
  (Finset.mem_filter.mp (((inputs dst).orderIsoOfFin rfl i).property)).2

def position {i} (e : Free dst i) : Fin (inputs dst).card :=
  ((inputs dst).orderIsoOfFin rfl).symm ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _,e⟩⟩

theorem read_position {i} (e : Free dst i) : readWire dst (position dst e) = i :=
  congrArg Subtype.val (((inputs dst).orderIsoOfFin rfl).apply_symm_apply _)

def scratchLines {a : ℕ} (h : a ≤ w) : Fin a ↪ Fin (full m n c q d w) where
  toFun i := aux m n c q d w (Fin.castLE h i)
  inj' := by
    intro i j e
    have z := congrArg Fin.val e
    simp only [aux,toHeader,Fin.val_natAdd,Fin.val_castAdd,Fin.val_castLE] at z
    exact Fin.ext (by omega)

structure Layout (fire : Fin (full m n c q d w))
    (alt : Fin k → Fin (full m n c q d w)) : Prop where
  gate : Free dst fire
  pass : ∀ j, Free dst (alt j)
  room : ∀ i j, aux m n c q d w i ≠ dst j

namespace Layout
variable {dst} {fire : Fin (full m n c q d w)} {alt : Fin k → Fin (full m n c q d w)}
  (L : Layout dst fire alt) (J : Boolean.Job (inputs dst).card k)
  (h : J.size + 3*k ≤ w)

def body := combine (readWire dst) (scratchLines (m := m) (n := n) (c := c) (q := q)
  (d := d) h) (fun i j => (free_read dst i).2 (j.castLE h))

include L in
theorem space (i j) : body J h i ≠ dst j := by
  cases i using Fin.addCases with
  | left i =>
    simp only [body,combine,Function.Embedding.coeFn_mk,Fin.append_left]
    exact (free_read dst i).1 j
  | right i =>
    simp only [body,combine,Function.Embedding.coeFn_mk,Fin.append_right]
    exact L.room _ _

def build : Mux dst where
  count := (inputs dst).card
  active := J
  gate := position dst L.gate
  alt i := position dst (L.pass i)
  wires := combine (body J h) dst (L.space J h)
  fixed i := Fin.append_right _ _ i

theorem tap_at (i : Fin (inputs dst).card) : (L.build J h).tap i = readWire dst i := by
  change combine (body J h) dst (L.space J h) ((i.castAdd (J.size+3*k)).castAdd k) = _
  rw [combL,body,combL]

theorem wired : (L.build J h).Wired fire alt := by
  refine ⟨(L.tap_at J h _).trans (read_position dst L.gate),
    funext (fun i => (L.tap_at J h _).trans (read_position dst (L.pass i))),?_⟩
  intro i
  refine ⟨i.castLE h,?_⟩
  change combine (body J h) dst (L.space J h)
    ((Fin.natAdd (inputs dst).card (show Fin (J.size+3*k) from i)).castAdd k) = _
  erw [combL,body,combR]
  rfl

theorem arithmetic (x : Bits (full m n c q d w)) :
    (L.build J h).arithmetic x = J.program.answer J.output (x ∘ readWire dst) := by
  have eq : (L.build J h).writer.data x = x ∘ readWire dst :=
    funext fun i => congrArg x (L.tap_at J h i)
  rw [Mux.arithmetic,eq]
  rfl

end Layout
end Fourier.Staircase.Exchange.OpenRun.Padding.Mux
