import Fourier.StaircaseCauchyOperands

/-!
# Three interval tests compiled on the lookup tape

The first borrow remains correct even if a later coordinate overflows
on an inactive endpoint. For live columns R[k-1] ≤ S[k-1], so the
signed origin bound suffices for the actual coordinate addition.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic

namespace Rung

theorem first {n k d : ℕ} {P : Program n k} {u : Args d (n+k)} {x : Bits n}
    {l r s o : ℕ} (p : Known P u x l r s o) :
    (run P u).bits x (.inr false) = decide (r < s) := by
  let a := ripple true P u.z d u.r u.s
  let v := u.move (step k d)
  let b := ripple true a.program v.z d v.s v.r
  let w := v.move (step (k+5*d) d)
  let c := ripple false b.program w.z d w.s w.origin
  let t := w.move (step (k+5*d+5*d) d)
  let e := ripple true c.program t.z d c.digits t.lo
  have keepB : Keeps a.program b.program := ripple_keeps _ _ _ _ _
  have keepC : Keeps b.program c.program := ripple_keeps _ _ _ _ _
  have keepE : Keeps c.program e.program := ripple_keeps _ _ _ _ _
  have h : a.program.values x a.flag = decide (Arithmetic.read P u.r x < Arithmetic.read P u.s x) :=
    borrow_lt _ _ _ _ _ p.z
  rw [p.left,p.right] at h
  exact ((keepB.trans (keepC.trans keepE (step _ _)) (step _ _)).use
    (by omega) x a.flag).trans h

end Rung

open DiagramWindow
namespace Ends
open Rows (Room endQuery)

def count (a : Plan) := 2^Shared.height a * 3

def locate (a : Plan) (j : ℕ) : Room a × Fin 3 :=
  if e : j < count a then finProdFinEquiv.symm ⟨j,e⟩ else (endQuery a,0)

def triple (a : Plan) (o : ℕ) (j : ℕ) := args a o (locate a j).1 (locate a j).2

abbrev Point (a : Plan) := (Room a × Fin 3) × Rung.Field a.d

def arithmetic (a : Plan) (o : ℕ) : Compact.Sheet (extra a) (Point a) :=
  let B := Rung.batch (triple a o)
  let W := B.compile (tape a) (lit a false) (count a)
  let k := B.size_ge (count a)
  let keep : Keeps (tape a) W.tape := B.compile_keeps _ _ _
  ⟨_,W.tape,⟨fun t => W.output ((finProdFinEquiv t.1).val,t.2),
    lift k ∘ lit a,fun x b => (keep.use k x _).trans (lit_read a x b)⟩⟩

theorem work (a : Plan) (o : ℕ) :
    (arithmetic a o).size ≤ cells a + count a*(20*a.d) :=
  Rung.batch_size (triple a o) _

def Assert {a : Plan} (R S : YoungDiagram) (T : Table a) (o : ℕ)
    (i : Room a × Fin 3) (out : Rung.Field a.d → Bool) :=
  let r := Side.atRow R S T i.1 (left i.2)
  let s := Side.atRow R S T i.1 (right i.2)
  out (.inr false) = decide (r < s) ∧
    (s+o < 2^a.d → Rung.Spec (tile T i.1).hi r s o out)

variable {R S : YoungDiagram} {a : Plan} {T : Table a}
    (h : Covers R S T) {o : ℕ} (fit : Fits R S a.d o) (v : Bool)

include h fit in
theorem tested (i : Room a) (u : Fin 3) : Assert R S T o (i,u)
    (fun b => (arithmetic a o).read (profile a v T) ((i,u),b)) := by
  let x := profile a v T
  let B := Rung.batch (triple a o)
  let spec (j : ℕ) := Assert R S T o (locate a j)
  have step : ∀ j < count a, ∀ {l} (e : cells a ≤ l) (Q : Program (extra a) l),
      Keeps (tape a) Q → spec j ((B.make j e Q).bits x) := by
    intro j _ l e Q keep
    have p := (args_known h fit v (locate a j).1 (locate a j).2).move e keep
    have bd := (bounded h (locate a j).1).2.1.trans fit.1
    exact ⟨Rung.first p,Rung.correct p bd⟩
  let j := finProdFinEquiv (i,u)
  have le : j.val < count a := j.isLt
  have eq := B.compile_correct (tape a) (lit a false) x spec step j.val le
  have location : locate a j.val = (i,u) := by
    rw [locate,dif_pos le,Fin.eta,show j = _ from rfl,finProdFinEquiv.symm_apply_apply]
  unfold spec at eq
  rw [location] at eq
  exact eq

include h fit in
theorem test_output (i : Room a) :
    Rung.Spec (tile T i).hi (tile T i).r (S.rowLen (tile T i).hi) o
      (fun b => (arithmetic a o).read (profile a v T) ((i,0),b)) :=
  (tested h fit v i 0).2 ((Nat.add_le_add_right (row_bound S _) o).trans_lt fit.2)

include h fit in
theorem test_input (i : Room a) (le : (tile T i).r ≤ (tile T i).s) :
    Rung.Spec (tile T i).hi (tile T i).s (tile T i).r o
      (fun b => (arithmetic a o).read (profile a v T) ((i,1),b)) :=
  (tested h fit v i 1).2
    ((Nat.add_le_add_right (le.trans (bounded h i).2.2.2) o).trans_lt fit.2)

include h fit in
theorem test_free (i : Room a) :
    Rung.Spec (tile T i).hi (R.rowLen (tile T i).hi) (S.rowLen (tile T i).hi) o
      (fun b => (arithmetic a o).read (profile a v T) ((i,2),b)) :=
  (tested h fit v i 2).2 ((Nat.add_le_add_right (row_bound S _) o).trans_lt fit.2)

end Ends
end Cuts
end Fourier.Staircase.Cauchy
