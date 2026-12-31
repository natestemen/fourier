import Fourier.StaircaseActiveTime

/-!
# Assembling ordinary events around a virtual cut

End scans and each ordinary meeting have their own machine fragment.
A cut event has its local bookkeeping followed by an exceptional
subroutine. Fragment concatenation adds the local times and takes
the maximum of successive child peaks.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Stream

variable {N q p r h k l x m b t w g a e u d : ℕ} {P : Machine.Program}
    {req : Requests N q} {A B Z : Point N q} {xs ys : Tape q}

abbrev Routine (N q : ℕ) := Job → Point N q → Point N q → ℕ → ℕ → Prop

inductive Sub (F : Routine N q) : Event → Point N q → Point N q → ℕ → ℕ → Prop
  | ordinary {e} (none : cut? e = Option.none) (a : Point N q) : Sub F e a a 0 0
  | cut {e j a b h w} (some : cut? e = Option.some j) (part : F j a b h w) :
      Sub F e a b h w

inductive Steps (P : Machine.Program) (req : Requests N q) (p r h b m : ℕ)
    (S : Stage q) (F : Routine N q) :
    List Event → Point N q → Point N q → ℕ → ℕ → Prop
  | done (a) : Steps P req p r h b m S F [] a a 0 0
  | cons {a l v z k w t u d g e es}
      (job : Fragment P req p r a l (pre m b e) (S.localWord e) 1 k w)
      (cost : k ≤ ((S.localWord e).length+1)*h)
      (part : Sub F e l v t u)
      (tail : Steps P req p r h b m S F es v z d g) :
      Steps P req p r h b m S F (e::es) a z (k+t+d) (max (max w u) g)

structure Region (P : Machine.Program) (req : Requests N q) (p r h b m x : ℕ)
    (S : Stage q) (F : Routine N q) (A Z : Point N q) (k w : ℕ) : Prop where
  runs : ∃ B C i j l a d e,
    Fragment P req p r A B (Budget.ends b m x) S.first 1 i a ∧ i ≤ (S.first.length+1)*h ∧
    Steps P req p r h b m S F S.events B C j d ∧
    Fragment P req p r C Z (Budget.ends b m x) S.last 1 l e ∧ l ≤ (S.last.length+1)*h ∧
    k = i+j+l ∧ w = max (max a d) e

variable {F : Routine N q} {S : Stage q} {f : Job → Tape q}
    (link : ∀ j a z k w, F j a z k w → Timed P req p r h a z (f j) k w)
include link

theorem Sub.compile {e : Event} (part : Sub F e A Z k w) :
    Timed P req p r h A Z (sub f e) k w := by
  cases part with
  | ordinary none a =>
    rw [sub,none]
    exact ⟨.done _,Nat.zero_le _⟩
  | cut some part =>
    rw [sub,some]
    exact link _ _ _ _ _ part

theorem Steps.compile {es : List Event} (run : Steps P req p r h b m S F es A Z k w) :
    Timed P req p r h A Z (S.middle f m b es) k w := by
  induction run with
  | done => exact ⟨.done _,Nat.zero_le _⟩
  | @cons a l v z k w t u d g e es job cost part tail ih =>
    let one : Piece q := ⟨S.localWord e,pre m b e,1⟩
    have joined := ((Timed.single (i := one) job cost).append (part.compile link)).append ih
    rw [Stage.middle,List.flatMap_cons,← Stage.middle]
    exact joined

theorem Region.compile (run : Region P req p r h b m x S F A Z k w) :
    Timed P req p r h A Z (S.tape f m b x) k w := by
  obtain ⟨B,C,i,j,l,a,d,e,first,cf,body,last,cl,rfl,rfl⟩ := run.runs
  let start : Piece q := ⟨S.first,Budget.ends b m x,1⟩
  let finish : Piece q := ⟨S.last,Budget.ends b m x,1⟩
  exact ((Timed.single (i := start) first cf).append (body.compile link)).append
    (Timed.single (i := finish) last cl)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
