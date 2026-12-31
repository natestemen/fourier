import Fourier.StaircaseFourierDevice

/-!
# Recursive Fourier requests including inverse transforms

The two constructors for large calls refer to physical scripts, not
to a gate or accuracy assertion for an unknown Fourier circuit. Only
finite-width calls admit a whole synthesized straight-line block.
-/

noncomputable section
namespace Fourier.Staircase.Transform.Timed
open CliffordT Strip

variable {m p b k n a r w D C u v e H J L G B q t l : ℕ} {R : Type} [Fintype R]
    {s : Orientation} {F : Factory m p b k} {X : Frame R b m p k n a r w}
    {P : Machine.Program} {T : Rates} {req : Requests m q}

structure RatesOK (T : Rates) (L H G C J B : ℕ) : Prop where
  gates : 3*((7*price H G C J B:ℕ):ℝ) ≤ T.gates
  space : (wireFactor L H C J : ℝ) ≤ T.space
  degree : 4 ≤ T.slotDegree

inductive Request (P : Machine.Program) (T : Rates) (m p : ℕ) :
    {q : ℕ} → Requests m q → Call → Point m q → Point m q → ℕ → Prop where
  | forward {R : Type} [Fintype R] {b k n a r w D C u v e H J L G B t l : ℕ}
      {s : Orientation} {F : Factory m p b k} {X : Frame R b m p k n a r w}
      {base : Requests m (cap n a r w D C u)} {i o : Machine.Config}
      (Z : Device F X s D C u v e H J L G B) (ok : RatesOK T L H G C J B)
      (trace : Script.Trace P base Z.arms.body.code i o t l)
      (time : Bisection.Timely T m p (call b) t) :
      Request P T m p base (call b) (Z.first i) (Z.last o) (Device.reserve X D C u+l)
  | backward {R : Type} [Fintype R] {b k n a r w D C u v e H J L G B t l : ℕ}
      {s : Orientation} {F : Factory m p b k} {X : Frame R b m p k n a r w}
      {base : Requests m (cap n a r w D C u)} {i o : Machine.Config}
      (Z : Device F X s D C u v e H J L G B) (ok : RatesOK T L H G C J B)
      (trace : Script.Trace P base Z.arms.body.adjoint.code i o t l)
      (time : Bisection.Timely T m p (call b) t) :
      Request P T m p base (call b) (Z.last i) (Z.first o) (Device.reserve X D C u+l)
  | fixed {b q t l : ℕ} {base : Requests m q} {x y : Point m q}
      (small : b < M) (job : Slot x.view y.view)
      (run : Machine.Run P x.pc y.pc (job.word.map Machine.token) t)
      (ok : job.error ≤ tol (localBits m p 1))
      (cost : LocalCost T m p (call b) job.word.length t l) :
      Request P T m p base (call b) x y l

theorem Request.expand {c : Call} {x y : Point m q} (a : Request P T m p req c x y l) :
    Bisection.Remaining c ∧ Expansion P T req p c x y l := by
  cases a with
  | @forward R _ b k n a r w D C u v e H J L G B t l s F X base i o Z ok trace time =>
    exact ⟨.inl rfl,Z.arms.forward F.small Z.early.wire_count ok.gates ok.space ok.degree trace time⟩
  | @backward R _ b k n a r w D C u v e H J L G B t l s F X base i o Z ok trace time =>
    exact ⟨.inl rfl,Z.arms.backward F.small Z.early.wire_count ok.gates ok.space ok.degree trace time⟩
  | @fixed b q t l base x y small job run ok cost =>
    have cs : FitsCalls (call b) [] := ⟨[],List.nil_sublist _,List.Perm.refl _⟩
    exact ⟨.inl rfl,[],_,_,_,1,1,0,cs,cost,rfl,le_rfl,le_rfl,Nat.one_le_pow _ _ (Nat.succ_pos _),
      Body.piece job run (by simpa using ok) (.done _)⟩

end Fourier.Staircase.Transform.Timed
