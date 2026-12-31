import Fourier.StaircaseProfileMount

/-!
# A Boolean record computation in the physical strip register

The oracle reads only the frozen tag. Its workspace is borrowed from
the sampler. Its answers occupy the mode, lower and upper banks, while
the entire tape of previously emitted letters bypasses the oracle.
-/

noncomputable section
namespace Fourier.Staircase.Profile.RecordLayout
open CliffordT CliffordT.Boolean CliffordT.Rotation

abbrev total (h q r v d c : ℕ) := h+q+2+r+r+v+d+c+1

set_option maxHeartbeats 500000 in
def wiring (h q r v d c : ℕ) : Fin (q+c+(2+r+r)) ↪ Fin (total h q r v d c) where
  toFun := Fin.addCases
    (Fin.addCases
      (fun j : Fin q => (((((((Fin.natAdd h j).castAdd 2).castAdd r).castAdd r).castAdd v).castAdd d).castAdd c).castSucc)
      (fun j : Fin c => (Fin.natAdd (h+q+2+r+r+v+d) j).castSucc))
    (Fin.addCases
      (Fin.addCases
        (fun j : Fin 2 => ((((((Fin.natAdd (h+q) j).castAdd r).castAdd r).castAdd v).castAdd d).castAdd c).castSucc)
        (fun j : Fin r => (((((Fin.natAdd (h+q+2) j).castAdd r).castAdd v).castAdd d).castAdd c).castSucc))
      (fun j : Fin r => ((((Fin.natAdd (h+q+2+r) j).castAdd v).castAdd d).castAdd c).castSucc))
  inj' := by
    intro i j e
    have decompose (x : Fin (q+c+(2+r+r))) :
        (∃ a : Fin q, x = (a.castAdd c).castAdd (2+r+r)) ∨
        (∃ a : Fin c, x = (Fin.natAdd q a).castAdd (2+r+r)) ∨
        (∃ a : Fin 2, x = Fin.natAdd (q+c) ((a.castAdd r).castAdd r)) ∨
        (∃ a : Fin r, x = Fin.natAdd (q+c) ((Fin.natAdd 2 a).castAdd r)) ∨
        (∃ a : Fin r, x = Fin.natAdd (q+c) (Fin.natAdd (2+r) a)) := by
      cases x using Fin.addCases with
      | left x =>
        cases x using Fin.addCases with
        | left x => exact .inl ⟨x,rfl⟩
        | right x => exact .inr (.inl ⟨x,rfl⟩)
      | right x =>
        cases x using Fin.addCases with
        | right x => exact .inr (.inr (.inr (.inr ⟨x,rfl⟩)))
        | left x =>
          cases x using Fin.addCases with
          | left x => exact .inr (.inr (.inl ⟨x,rfl⟩))
          | right x => exact .inr (.inr (.inr (.inl ⟨x,rfl⟩)))
    rcases decompose i with ⟨i,rfl⟩|⟨i,rfl⟩|⟨i,rfl⟩|⟨i,rfl⟩|⟨i,rfl⟩
    all_goals rcases decompose j with ⟨j,rfl⟩|⟨j,rfl⟩|⟨j,rfl⟩|⟨j,rfl⟩|⟨j,rfl⟩
    all_goals
      simp only [Fin.addCases_left,Fin.addCases_right,Fin.ext_iff,Fin.val_castSucc,Fin.val_castAdd,
        Fin.val_natAdd] at e ⊢
      omega

variable {q h r v d c : ℕ}
    (w : Bits h) (tag : Bits q) (s : Bits 2) (l u : Bits r)

def ribbon (v d c : ℕ) : Bits (total h q r v d c) :=
  let recBits := Fin.append (Fin.append (Fin.append (Fin.append w tag) s) l) u
  join (fresh c (Fin.append (Fin.append recBits (blank v)) (blank d))) (blank 1)

theorem early {n : ℕ} (x : Bits n) (j : Fin n) :
    join (fresh c x) (blank 1) (j.castAdd c).castSucc = x j := by
  simp [fresh]

theorem late {n : ℕ} (x : Bits n) (j : Fin c) :
    join (fresh c x) (blank 1) (Fin.natAdd n j).castSucc = false := by
  rw [join_old]
  simp [fresh]

theorem read (v d c : ℕ) :
    ribbon w tag s l u v d c ∘ wiring h q r v d c =
      layout c tag (Fin.append (Fin.append s l) u) := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    cases i using Fin.addCases with
    | left i =>
      simp only [Function.comp_apply,ribbon,wiring,Function.Embedding.coeFn_mk,Fin.addCases_left,
        early,Fin.append_left,Fin.append_right]
      exact (layout_input _ _ i).symm
    | right i =>
      simp only [Function.comp_apply,ribbon,wiring,Function.Embedding.coeFn_mk,
        Fin.addCases_left,Fin.addCases_right,late]
      exact (layout_zero _ _ _ (by simp) (by simp)).symm
  | right i =>
    have last : layout c tag (Fin.append (Fin.append s l) u) (Fin.natAdd (q+c) i) =
        Fin.append (Fin.append s l) u i := layout_output _ _ i
    rw [last]
    cases i using Fin.addCases with
    | left i => cases i using Fin.addCases <;>
        simp only [Function.comp_apply,ribbon,wiring,Function.Embedding.coeFn_mk,
          Fin.addCases_right,Fin.addCases_left,early,Fin.append_left,Fin.append_right]
    | right i =>
      simp only [Function.comp_apply,ribbon,wiring,Function.Embedding.coeFn_mk,
        Fin.addCases_right,early,Fin.append_left,Fin.append_right]

theorem outside (v d c : ℕ) :
    SameOutside (wiring h q r v d c) (ribbon w tag (blank _) (blank _) (blank _) v d c)
      (ribbon w tag s l u v d c) := by
  intro i miss
  cases i using Fin.lastCases with
  | last => simp only [ribbon,join_last]
  | cast i =>
    cases i using Fin.addCases with
    | right i => simp only [ribbon,late]
    | left i =>
      simp only [ribbon,early]
      cases i using Fin.addCases with
      | right i => simp only [Fin.append_right]
      | left i =>
        rw [Fin.append_left,Fin.append_left]
        cases i using Fin.addCases with
        | right i => simp only [Fin.append_right]
        | left i =>
          rw [Fin.append_left,Fin.append_left]
          cases i using Fin.addCases with
          | right i =>
            exact (miss ⟨Fin.natAdd (q+c) (Fin.natAdd (2+r) i),by
              simp only [wiring,Function.Embedding.coeFn_mk,Fin.addCases_right]⟩).elim
          | left i =>
            rw [Fin.append_left,Fin.append_left]
            cases i using Fin.addCases with
            | right i =>
              exact (miss ⟨Fin.natAdd (q+c) ((Fin.natAdd 2 i).castAdd r),by
                simp only [wiring,Function.Embedding.coeFn_mk,Fin.addCases_right,Fin.addCases_left]⟩).elim
            | left i =>
              rw [Fin.append_left,Fin.append_left]
              cases i using Fin.addCases with
              | right i =>
                exact (miss ⟨Fin.natAdd (q+c) ((i.castAdd r).castAdd r),by
                  simp only [wiring,Function.Embedding.coeFn_mk,Fin.addCases_right,Fin.addCases_left]⟩).elim
              | left i => simp only [Fin.append_left]

end Fourier.Staircase.Profile.RecordLayout
