import Fourier.StaircaseActiveControlCost

/-!
# Original and reduced lengths of a seeded tie

The extra tag stores the two physical plan lengths already specified
by the outer exchange. The answers in the temporary register give
exactly those lengths with the pending hits removed. This also proves
the promised bounds of the reduced job.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Seed
open Primary Young.Cut.Panel Contents CliffordT

variable {m b q x N : ℕ} (S : Seed m b q x)

theorem original_left : S.tie.original false = S.P.x := by
  have h := joint_plan S.V S.D S.xs S.ys S.P S.rank S.left S.right
  exact congrArg₂ Nat.sub h.b.symm h.a.symm

theorem original_right : S.tie.original true = S.P.y := by
  have h := joint_plan S.V S.D S.xs S.ys S.P S.rank S.left S.right
  exact congrArg₂ Nat.sub h.c.symm h.b.symm

theorem actual (j : S.tie.Start) :
    (S.tie.reduced j).x = S.P.x - Count.weight (S.tie.lowBank j) ∧
    (S.tie.reduced j).y = S.P.y - Count.weight (S.tie.highBank j) := by
  rw [← S.original_left,← S.original_right,← S.tie.low_width j,← S.tie.high_width j,
    Nat.add_sub_cancel,Nat.add_sub_cancel]
  exact ⟨rfl,rfl⟩

theorem reduced_inside (j : S.tie.Start) : Within x b (S.tie.reduced j) := by
  obtain ⟨left,right⟩ := S.actual j
  exact ⟨left.le.trans ((Nat.sub_le _ _).trans S.inside.1),
    right.le.trans ((Nat.sub_le _ _).trans S.inside.2)⟩

theorem control_bound (small : m ≤ 2*N) : m < 2^(2+sizeBits N) := by
  unfold sizeBits
  rw [pow_add,pow_add]
  have := Layout.ceilLog_cover (N+1)
  omega

variable {ι : Type} {d : ℕ} (z : ι ↪ Bits d) (s : ι → Seed m b q x)

theorem tag_eq (w : ℕ) (i : ι) :
    Count.labels w z (family s) i =
      Fin.append (z i) (Count.Counter.label w (s i).P.x (s i).P.y) := by
  rw [← (s i).original_left,← (s i).original_right]
  rfl

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Seed
