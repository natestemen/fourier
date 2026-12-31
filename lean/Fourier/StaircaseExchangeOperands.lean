import Fourier.StaircaseExchangeWords

/-!
# Both signed operands at their actual positions

The job offsets include the full preceding list, even through a
sequence of reversed merges. Stability gives the exact permutation
on those intervals and its identity action on the spectators.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Secondary Young Contents Carrier.Circuit
open Young.Cut.Panel (Plan)
open Primary (Chain)

variable {N v j : ℕ} {P : Plan N} {X : Type} {D : Action N X} {u : X → ℂ}

theorem run_shift (N a : ℕ) (w : Slot → ℕ) (p : List Slot) (ms : List Move) :
    run N w a (ms.map (Move.shift p)) = run N w (a+width w p) ms := by
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    rw [List.map_cons,run,run,ih]
    congr 1
    simp only [Move.run,Move.shift,width_append,← Nat.add_assoc]

namespace Job

def input (t : Job) (r : List Slot) := t.pre ++ t.xs ++ t.ys ++ r
def output (t : Job) (r : List Slot) := t.pre ++ t.ys ++ t.xs ++ r
def base (t : Job) (A : Shapes P v j) := P.a + width (volume A) t.pre

def Fits (t : Job) (A : Shapes P v j) :=
  t.base A + (width (volume A) t.xs + width (volume A) t.ys) ≤ N

def plan (t : Job) (A : Shapes P v j) (h : t.Fits A) :=
  Benes.panelPlan (t.base A) (width (volume A) t.xs) (width (volume A) t.ys) h

def operands (t : Job) (A : Shapes P v j) (z : ℕ) : Primary.Pair where
  entries d := if d then word A z t.right t.ys else word A z t.left t.xs
  sign d := Seeds.orient (if d then t.right else t.left)

variable {t : Job} {A : Shapes P v j} {z : ℕ} {r : List Slot}

theorem fits (h : P.a + width (volume A) (t.input r) ≤ N) : t.Fits A := by
  simp only [Fits,base,input,width_append] at *
  omega

theorem trace (t : Job) (r : List Slot) : Trace (t.input r) t.moves (t.output r) := by
  simpa only [input,output,List.append_assoc] using (cross_trace t.xs t.ys).context t.pre r

theorem plan_perm (nd : (t.input r).Nodup) (h : t.Fits A) :
    (t.plan A h).perm = (run N (volume A) P.a t.moves).perm := by
  have nd' := (t.trace r).perm.nodup_iff.mp nd
  rw [output,List.append_assoc t.pre] at nd'
  have pair := (List.nodup_append.mp (List.nodup_append.mp nd').1).2.1
  rw [plan,Benes.panelPlan_perm,moves,run_shift]
  exact ((cross_trace t.xs t.ys).exchange pair h).symm

theorem operands_fit (h : t.Fits A)
    (hx : (word A z t.left t.xs).sum = width (volume A) t.xs)
    (hy : (word A z t.right t.ys).sum = width (volume A) t.ys) :
    (t.operands A z).Fits N (t.base A) := by
  rw [Primary.Pair.Fits,Primary.Pair.input,width_append,Primary.Pair.total,Primary.Pair.total]
  simpa only [operands,Bool.false_eq_true,if_false,if_true,hx,hy] using h

structure Ready (D : Action N X) (t : Job) (A : Shapes P v j) (z : ℕ) (u : X → ℂ) : Prop where
  first : Chain D (Seeds.orient t.left) u (t.base A) (word A z t.left t.xs)
    (t.base A + width (volume A) t.xs)
  second : Chain D (Seeds.orient t.right) u (t.base A + width (volume A) t.xs)
    (word A z t.right t.ys) (t.base A + width (volume A) t.xs + width (volume A) t.ys)

theorem Ready.sums (a : Ready D t A z u) :
    (word A z t.left t.xs).sum = width (volume A) t.xs ∧
    (word A z t.right t.ys).sum = width (volume A) t.ys :=
  ⟨Nat.add_left_cancel a.first.sum,Nat.add_left_cancel a.second.sum⟩

theorem Ready.signed (a : Ready D t A z u) :
    (t.operands A z).Signed D (t.base A) u := by
  intro side
  cases side
  · simpa only [Primary.Pair.origin,operands,Bool.false_eq_true,if_false,Nat.add_zero,
      a.sums.1] using a.first
  · simpa only [Primary.Pair.origin,operands,Bool.false_eq_true,if_false,if_true,
      a.sums.1,a.sums.2] using a.second

theorem Ready.pair_perm (a : Ready D t A z u) (h : t.Fits A) :
    ((t.operands A z).program N (t.base A)).perm = (t.plan A h).perm := by
  rw [Primary.Pair.program_perm _ (operands_fit h a.sums.1 a.sums.2),
    plan,Benes.panelPlan_perm]
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Benes.panel_at,Benes.panel_at,Primary.Pair.total,Primary.Pair.total]
  simp only [operands,Bool.false_eq_true,if_false,if_true,a.sums.1,a.sums.2]

end Job
end Fourier.Staircase.Exchange
