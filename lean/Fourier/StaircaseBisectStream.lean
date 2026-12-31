import Fourier.StaircaseBisectColors

/-!
# Generating all bisection controls before applying any Young action

Both children read the retained array. Their instruction histories
can be kept simultaneously without exceeding the workspace budget.
The public tape order includes every repeated gather.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT Benes
variable {ι : Type} {n b d C a N : ℕ} {X : ι → Bits n} {P : File X}

theorem settings_adj (p : Benes.Program N) : settings p.adj = (settings p).reverse := by
  induction p with
  | gate g => cases g <;> rfl
  | _ => simp_all [Program.adj,settings]

theorem bank_stream (fit : a+b ≤ N) {f : ι → Fin b → Bool}
    (h : P.Colors f) (j : ℕ) : P.Stream (fun i => settings (bankAt a fit (f i) j)) := by
  induction j with
  | zero => exact ⟨[],fun _ => rfl⟩
  | succ j ih =>
    by_cases hj : j < b/2
    · obtain ⟨k,hk⟩ := h (even ⟨j,hj⟩)
      have bit : P.Stream (fun i => [f i (even ⟨j,hj⟩)]) :=
        ⟨[k],fun i => by rw [List.map_singleton,hk]⟩
      simp only [bankAt,dif_pos hj]
      exact ih.append bit
    simp only [bankAt,dif_neg hj]
    exact ih

theorem assembly_stream {g : ι → GroupN b} (fit : a+b ≤ N)
    {x y : ι → Benes.Program N} (c : P.Constants)
    (first : P.Colors (fun i => input (g i))) (last : P.Colors (fun i => output (g i)))
    (hi : P.Stream (fun i => settings (x i))) (lo : P.Stream (fun i => settings (y i))) :
    P.Stream (fun i => settings (assembly (g i) a fit (x i) (y i))) := by
  have start := bank_stream fit first (b/2)
  have finish := (bank_stream fit last (b/2)).reverse
  have forward := c.stream (settings (gatherAt a b fit))
  have backward := c.stream (settings (gatherAt a b fit).adj)
  have combined := ((((start.append forward).append hi).append lo).append backward).append finish
  simp only [assembly,settings,settings_adj] at combined ⊢
  exact combined

def work (C d b : ℕ) := levelCost C d b * Nat.clog 2 b

theorem split_cost (C d : ℕ) (h : 2 ≤ b) :
    levelCost C d b + work C d ((b+1)/2) + work C d (b/2) ≤ work C d b := by
  have level := Nat.clog_of_two_le (by decide : 1 < 2) h
  rw [show b+2-1=b+1 by omega] at level
  have dep := Nat.clog_monotone 2 (show b/2 ≤ (b+1)/2 by omega)
  have merge : levelCost C d ((b+1)/2) + levelCost C d (b/2) = levelCost C d b := by
    rw [levelCost,levelCost,levelCost,← Nat.add_mul,show (b+1)/2+b/2=b by omega]
  unfold work
  rw [level,Nat.mul_add,Nat.mul_one,Nat.add_comm _ (levelCost C d b),Nat.add_assoc]
  refine Nat.add_le_add_left ?_ _
  exact (Nat.add_le_add_left (Nat.mul_le_mul_left _ dep) _).trans_eq (by rw [← Nat.add_mul,merge])

theorem action_stream (lib : Primitives C) (hd : 1 ≤ d)
    (fit : a+b ≤ N) {g : ι → GroupN b} (bound : b+1 ≤ 2^d)
    (c : P.Constants) (h : P.Perm g) :
    ∃ Q, P.Grows Q (work C d b) ∧
      Q.Stream (fun i => settings (actionAt a fit (g i))) := by
  induction b using Nat.strong_induction_on generalizing P a with
  | h b ih =>
    by_cases zero : b = 0
    · refine ⟨P,(File.Grows.refl _).mono (Nat.zero_le _),[],fun i => ?_⟩
      change [] = settings (actionAt a fit (g i))
      rw [actionAt,dif_pos zero]; rfl
    by_cases small : b < 2
    · refine ⟨P,(File.Grows.refl _).mono (Nat.zero_le _),[],fun i => ?_⟩
      change [] = settings (actionAt a fit (g i))
      rw [actionAt,dif_neg zero,dif_pos small]; rfl
    obtain ⟨Q,hq,first,last,up,down⟩ := controls lib hd bound (by omega) c h
    obtain ⟨R,hr,hi⟩ := ih ((b+1)/2) (by omega) (a := a) (by omega) (by omega)
      (hq.constants c) up
    obtain ⟨S,hs,lo⟩ := ih (b/2) (by omega) (a := a+(b+1)/2) (by omega) (by omega)
      ((hq.trans hr).constants c) (hr.perm down)
    have keep := hr.trans hs
    have paid := (hq.trans hr).trans hs
    refine ⟨S,paid.mono (split_cost _ _ (by omega)),?_⟩
    have eq (i : ι) : settings (actionAt a fit (g i)) =
        settings (assembly (g i) a fit
          (actionAt a (by omega : a+(b+1)/2 ≤ N) (upperChild (g i)))
          (actionAt (a+(b+1)/2) (by omega : a+(b+1)/2+b/2 ≤ N) (lowerChild (g i)))) := by
      rw [actionAt,dif_neg zero,dif_neg small]; rfl
    simp only [eq]
    exact assembly_stream fit (paid.constants c) (keep.colors first) (keep.colors last)
      (hs.stream hi) lo

theorem work_le (C : ℕ) (bound : b+1 ≤ 2^d) : work C d b ≤ 14*C*b*d^5 := by
  have dep : Nat.clog 2 b ≤ d := Nat.clog_le_of_le_pow ((Nat.le_succ _).trans bound)
  exact (Nat.mul_le_mul_left _ dep).trans_eq (by unfold levelCost; ring)

end Fourier.Staircase.Bisection.Controls
