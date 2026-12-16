import Fourier.GridBits

/-!
# Terminal readout has the empty gate list

The encoded pair of tableaux is already the terminal path of boxes.
The memory bank and pending table are blank there. This holds on
arbitrary output vectors, so the inverse needs no encoding gates.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
open Layout Young Strip CliffordT Contents.Reading.Bank Carrier.Circuit

variable {n b r : ℕ} {R : Type} [Fintype R] (ref : R ↪ Bits r) (a : ℕ)
    (s : Orientation) (sch : Schedule b) (small : n ≤ b)

private def emptyFile {C : Cuts n b} (x : Register C s R) : Prop :=
  x.2.2.1 = blank _

theorem at_end :
    ((tape ref a s sch small).reg (endCuts n b)).comp (atOutput n b s R) =
      (tape ref a s sch small).finish := by
  let c := internal ref a s (endCuts n b)
  let e := outputCode (R := R) s n b
  apply LinearIsometry.ext
  intro v
  ext u
  change Code.encode c (atOutput n b s R v) u = Code.encode (e.trans c) v u
  by_cases inReg : u ∈ Set.range c
  · obtain ⟨⟨d,t,m,y⟩,rfl⟩ := inReg
    rw [Code.present]
    by_cases free : m = blank _
    · subst m
      obtain ⟨l,rfl⟩ := (terminalEquiv s d.val).surjective y
      let i : Output n R := (⟨d,l⟩,t)
      change put (blank _) (fun z => v (⟨d,(terminalEquiv s d.val).symm z⟩,t))
        (blank _) (terminalEquiv s d.val l) = Code.encode (e.trans c) v ((e.trans c) i)
      rw [Code.present]
      simp [put,i]
    · rw [Code.outside]
      · change put (blank _) _ m y = 0
        rw [put,if_neg free]
        rfl
      · rintro ⟨i,h⟩
        have eq : e i = ⟨d,t,m,y⟩ := c.injective h
        exact free (show emptyFile (C := endCuts n b) (s := s) (R := R) ⟨d,t,m,y⟩ from
          eq ▸ (show emptyFile s (e i) from rfl))
  · rw [Code.outside _ _ _ inReg, Code.outside]
    rintro ⟨i,h⟩
    exact inReg ⟨e i,h⟩

def readout :
    CliffordT.Segment (((tape ref a s sch small).reg (endCuts n b)).comp (atOutput n b s R))
      (tape ref a s sch small).finish :=
  (CliffordT.Segment.skip _).align rfl (at_end ref a s sch small)

theorem readout_emit : (readout ref a s sch small).emit = [] := rfl
theorem readout_trace : (readout ref a s sch small).trace = [] := rfl

end Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
