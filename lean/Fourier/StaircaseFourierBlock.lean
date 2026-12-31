import Fourier.StaircaseFourierScript

/-!
# Compositional budgets for subroutines of the large Fourier call

Only the operations implemented at this level use local gates or
precision slots. A child contributes one occurrence and its actual
reserve. A trace of the adjoint has exactly the same local budget.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform
open CliffordT

variable {m p b q g t r w : ℕ} {P : Machine.Program} {spec : Requests m q}

variable {x y z : Image m q} {cs ds : List Call} {G J H K L : ℕ} {R : Rates}

structure Block (p : ℕ) (x y : Image m q) (cs : List Call) (g r : ℕ) where
  code : Script p x y
  fits : code.calls.Subperm cs
  gates : code.length ≤ g
  marks : code.count ≤ r

namespace Block

def pass (p : ℕ) (x : Image m q) : Block p x x [] 0 0 :=
  ⟨.pass _,.refl _,le_rfl,le_rfl⟩

def invoke (p : ℕ) (c : Call) (x y : Image m q) : Block p x y [c] 0 0 :=
  ⟨.child c x y,.refl _,le_rfl,le_rfl⟩

def piece (p : ℕ) (job : Slot x y) (marks : ℕ)
    (ok : job.error ≤ (marks:ℝ)*tol (localBits m p (slots m))) :
    Block p x y [] job.word.length marks :=
  ⟨.gates job marks ok,.refl _,le_rfl,le_rfl⟩

def exactWord (p : ℕ) (gs : Circuit q) (ok : ∀ v, eval gs (x v) = y v) :
    Block p x y [] gs.length 0 :=
  piece p ⟨gs,0,le_rfl,by intro v; simp [ok]⟩ 0 (by simp)

def thenDo (a : Block p x y cs G J) (d : Block p y z ds H K) :
    Block p x z (cs++ds) (G+H) (J+K) :=
  ⟨.join a.code d.code,a.fits.append d.fits,Nat.add_le_add a.gates d.gates,
    Nat.add_le_add a.marks d.marks⟩

def limit (a : Block p x y cs G J) (hc : cs.Subperm ds) (hg : G ≤ H) (hj : J ≤ K) :
    Block p x y ds H K := ⟨a.code,a.fits.trans hc,a.gates.trans hg,a.marks.trans hj⟩

def adjoint (a : Block p x y cs G J) : Block p y x cs G J :=
  ⟨a.code.adjoint,by
    rw [Script.adjoint_calls]
    exact (List.reverse_perm _).subperm.trans a.fits,
    by rw [Script.adjoint_length]; exact a.gates,
    by rw [Script.adjoint_count]; exact a.marks⟩

theorem expand {i o : Machine.Config} {s : ℕ} (a : Block p x y cs G J)
    (big : M ≤ b) (small : b ≤ m) (fit : cs.Subperm (fourierOrder b (ranks (b/M))))
    (hg : G ≤ H*volume m p b) (hj : J ≤ 8*quota b) (hs : s ≤ L*storage m p b)
    (rate : 3*(H:ℝ) ≤ R.gates) (memory : (L:ℝ) ≤ R.space) (degree : 4 ≤ R.slotDegree)
    (trace : Script.Trace P spec a.code i o t w)
    (time : Bisection.Timely R m p (call b) t) :
    Expansion P R spec p (call b) ⟨i,x⟩ ⟨o,y⟩ (s+w) := by
  have h : FitsCalls (call b) a.code.calls := by
    apply FitsCalls.of_order
    rw [show orderedChildren (call b) = fourierOrder b (ranks (b/M)) by
      simp [orderedChildren,Nat.not_lt.mpr big]]
    exact a.fits.trans fit
  have hb : 1 ≤ b := (by decide : 1 ≤ M).trans big
  exact ⟨_,_,_,_,_,slots m,_,h,local_price hb (a.gates.trans hg) hs rate memory time,rfl,
    a.marks.trans (hj.trans (allowance big small)),Nat.one_le_pow _ _ (Nat.succ_pos _),
    Nat.pow_le_pow_right (Nat.succ_pos _) degree,trace.body⟩

end Block

variable {R' : Type} [Fintype R'] {s : Strip.Orientation} {Q : ℕ} {A : Address b R' q Q}
    {E : Maps b R' s q} {big : M ≤ b} {late : Bool}

def Region.block (u : Region A E big late m p) (j : Logical m →ₗᵢ[ℂ] Source b R') :
    Block p ((view A E late false).comp j) ((view A E late true).comp j)
      [] u.word.length (quota b) :=
  Block.piece p ⟨u.word,Region.loss b m p,mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _),by
    intro v
    simpa only [LinearIsometry.comp_apply,LinearIsometry.norm_map] using u.close (j v)⟩
      (quota b) le_rfl

end Fourier.Staircase.Transform
