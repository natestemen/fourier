import Fourier.StaircaseCauchyParity
import Fourier.BooleanForward

/-!
# Endpoints of the common plateau array

Each row cut k>0 uses data from the record ending there and the
record beginning there. Also query k=0 once, with no preceding
record. Empty slots have preceding lengths zero and never satisfy
the strict activation test.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow

def profile (a : Plan) (v : Bool) (T : Table a) : Bits (extra a) :=
  Fin.append (fun _ : Fin 1 => v) (words a T)

namespace Ends
open Rows (Room extend endQuery)
variable {R S : YoungDiagram} {a : Plan} {T : Table a} (h : Covers R S T)

def tile (T : Table a) (i : Room a) : Tile :=
  if p : i.val < 2*a.K then T ⟨i.val,p⟩ else empty

theorem base (T : Table a) (i : Fin (2*a.K)) : tile T (extend a i) = T i := by
  simp [tile,extend]

theorem zero (T : Table a) : tile T (endQuery a) = empty := by
  simp [tile,endQuery]

include h in
theorem bounded (i : Room a) :
    (tile T i).lo ≤ (tile T i).hi ∧ (tile T i).hi ≤ R.card+S.card ∧
      (tile T i).r ≤ R.card ∧ (tile T i).s ≤ S.card := by
  rw [tile]
  split
  · exact h.bounded _
  · simp [empty]

include h in
theorem real (i : Room a) (p : 0 < (tile T i).hi) :
    (tile T i).lo < (tile T i).hi := by
  rw [tile] at p ⊢
  split at p
  · next e =>
    rw [dif_pos e]
    rcases h.legal ⟨i.val,e⟩ with z|live
    · simp [z,empty] at p
    · exact live.1
  · simp [empty] at p

include h in
theorem full (i : Room a) (p : (tile T i).hi = 0) : tile T i = empty := by
  rw [tile] at p ⊢
  split at p
  · next e =>
    rw [dif_pos e]
    exact (h.legal _).resolve_right (fun t => by omega)
  · next e => rw [dif_neg e]

include h in
theorem plateau (i : Room a) (j : ℕ) (p : In (tile T i) j) :
    R.rowLen j = (tile T i).r ∧ S.rowLen j = (tile T i).s := by
  rw [tile] at p ⊢
  split at p
  · next e =>
    rw [dif_pos e]
    exact h.rows _ _ p
  · simp [In,empty] at p

include h in
theorem covers (j : ℕ) (hj : j < R.card + S.card) : ∃! i : Room a, In (tile T i) j := by
  obtain ⟨i,live,eq⟩ := h.cover j hj
  refine ⟨extend a i, by simpa only [base] using live, ?_⟩
  intro k hk
  by_cases p : k.val < 2*a.K
  · have e : k = extend a ⟨k.val,p⟩ := Fin.ext rfl
    rw [e,base] at hk
    rw [e,eq _ hk]
  · simp [tile,p,In,empty] at hk

include h in
theorem end_only {i j : Room a} {k : ℕ}
    (l : (tile T i).hi = k+1) (r : (tile T j).hi = k+1) : i = j := by
  have lt := real h i (by omega)
  have gt := real h j (by omega)
  have inside := (bounded h i).2.1
  exact (covers h k (by omega)).unique (show In (tile T i) k from ⟨by omega,by omega⟩)
    (show In (tile T j) k from ⟨by omega,by omega⟩)

include h in
theorem end_rows {i : Room a} {k : ℕ} (e : (tile T i).hi = k+1) :
    R.rowLen k = (tile T i).r ∧ S.rowLen k = (tile T i).s := by
  have := real h i (by omega)
  exact plateau h i k ⟨by omega,by omega⟩

include h in
theorem end_exists {k : ℕ} (le : k+1 ≤ R.card+S.card)
    (split : R.rowLen k ≠ R.rowLen (k+1) ∨ S.rowLen k ≠ S.rowLen (k+1)) :
    ∃ i : Room a, (tile T i).hi = k+1 := by
  obtain ⟨i,mem,_⟩ := covers h k le
  refine ⟨i,?_⟩
  have first := plateau h i k mem
  obtain ⟨lo,hi⟩ := mem
  by_contra ne
  have last := plateau h i (k+1) ⟨by omega,by omega⟩
  exact split.elim (fun e => e (first.1.trans last.1.symm)) (fun e => e (first.2.trans last.2.symm))

include h in
theorem start_exists (i : Room a) (p : (tile T i).hi < R.card+S.card) :
    ∃ j, (tile T j).lo = (tile T i).hi ∧ 0 < (tile T j).hi := by
  obtain ⟨j,⟨lo,hi⟩,_⟩ := covers h _ p
  refine ⟨j,?_,by omega⟩
  by_contra ne
  generalize e : (tile T i).hi = k at p lo hi ne
  cases k with
  | zero => omega
  | succ k =>
    have lt := real h i (by omega)
    have eq := (covers h k (by omega)).unique (show In (tile T i) k from ⟨by omega,by omega⟩)
      (show In (tile T j) k from ⟨by omega,by omega⟩)
    subst j
    omega

end Ends
end Cuts
end Fourier.Staircase.Cauchy
