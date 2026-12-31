import Fourier.StaircaseStripTape

/-!
# A sequence of signed emissions with one shared workspace

The slots are named by an embedding, so the caller may request any
subsequence of the tape in any fixed order. In particular this covers
the reverse-word convention for an adjoint strip contraction.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Tape
open CliffordT CliffordT.Synthesis CliffordT.Rotation Strip FiniteExterior

variable {h k : ℕ} (a : Plan) (b r : ℕ) (K : Routine) (ok : r ≤ a.K)

def letter (ok : r ≤ a.K) (j : Fin h) : Circuit (wires a b r h) :=
  (block a b r j).placeAt (Step.circuit a (front b h a.d) r K ok)

def unit (ok : r ≤ a.K) (j : Fin h) : Unitary (wires a b r h) :=
  (block a b r j).renamed (Step.ideal a (front b h a.d) r ok)

theorem close (j : Fin h) :
    Switch.Close (letter a b r K ok j) (unit a b r ok j) (tol a.r) :=
  (block a b r j).close (Step.close a _ r K ok)

theorem count_letter (j : Fin h) :
    (letter a b r K ok j).length ≤ Step.cost a K := by
  rw [letter,Ports.length]
  exact Step.gates _ _ _ _ _

section
variable {a b r} (D : Stock a r) (p : Bits b) (s : Orientation) (w : words h a.d)
    (j : Fin h) (free : w j = fun _ => false)
    {z : Fin (k+1) → ℕ} (e : D.lines.Lists z)

include free in
theorem emit (K : Routine) (o : ℕ) (ok : r ≤ a.K) :
    unit a b r ok j (frame D p s w) =
      ∑ i : D.lines.Active, (coefficient s (Lines.labels o z) (e.rank i) : ℂ) •
        frame (D.drop i) p s (Function.update w j (D.upper i.val)) := by
  have start := move j D p s w (fun _ => false) free
  have unchanged : Function.update w j (fun _ => false) = w := by
    rw [← free,Function.update_eq_self]
  rw [unchanged] at start
  have initial : (block a b r j).move (frame D p s w) =
      Pack.clean D (header p w) s (fun _ : Fin (plan a).d => false) := start
  rw [unit,Ports.renamed,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    initial]
  rw [Step.emit D (header p w) s e K o ok,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,← move j (D.drop i) p s w (D.upper i.val) free,
    LinearIsometryEquiv.symm_apply_apply]

end

def rest (e : Fin (k+1) ↪ Fin h) : Fin k ↪ Fin h :=
  ⟨fun i => e i.succ,fun _ _ eq => Fin.succ_injective _ (e.injective eq)⟩

def circuit (ok : r ≤ a.K) : {k : ℕ} → (Fin k ↪ Fin h) → Circuit (wires a b r h)
  | 0,_ => []
  | _+1,e => letter a b r K ok (e 0) ++ circuit ok (rest e)

def ideal (ok : r ≤ a.K) : {k : ℕ} → (Fin k ↪ Fin h) → Unitary (wires a b r h)
  | 0,_ => LinearIsometryEquiv.refl ℂ _
  | _+1,e => (unit a b r ok (e 0)).trans (ideal ok (rest e))

theorem gates (e : Fin k ↪ Fin h) : (circuit a b r K ok e).length ≤ k*Step.cost a K := by
  induction k with
  | zero => simp [circuit]
  | succ k ih =>
    rw [circuit,List.length_append,Nat.succ_mul,Nat.add_comm]
    exact Nat.add_le_add (ih _) (count_letter _ _ _ _ _ _)

private theorem together {n : ℕ} {g f : Circuit n} {U V : Unitary n} {δ η : ℝ}
    (a : Switch.Close g U δ) (b : Switch.Close f V η) :
    Switch.Close (g ++ f) (U.trans V) (δ+η) := by
  intro x
  rw [eval_append,add_mul]
  apply (dist_triangle _ (eval f (U x)) _).trans
  rw [(eval f).isometry.dist_eq]
  exact add_le_add (a x) ((b _).trans_eq (by rw [U.norm_map]))

theorem accuracy (e : Fin k ↪ Fin h) :
    Switch.Close (circuit a b r K ok e) (ideal a b r ok e) (k*tol a.r) := by
  induction k with
  | zero => intro x; simp [circuit,ideal]
  | succ k ih =>
    rw [circuit,ideal,Nat.cast_succ,add_mul,one_mul,add_comm _ (tol a.r)]
    exact together (close _ _ _ _ _ _) (ih _)

include ok in
theorem space (h : ℕ) : wires a b r h ≤ h*(a.d+1)+b+Step.workspace a := by
  exact Step.space a (front b h a.d) r ok

end Fourier.Staircase.Peel.Tape
