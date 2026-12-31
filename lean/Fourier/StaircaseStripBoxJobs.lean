import Fourier.StaircaseStripBoxPayload
import Fourier.FmmOperands

/-!
# Reading one corner with the public box width

Box indices and signed contents have different lengths. Projection
and zero extension use only wire references.
-/

namespace Fourier.Staircase.Peel.Box
open Contents CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Fmm

variable {n w d : ℕ}

theorem take_bit (le : d ≤ w) (a : ℕ) (i : Fin d) :
    Digit.binary w a (i.castLE le) = Digit.binary d a i := by
  induction d generalizing w a with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    cases w with
    | zero => omega
    | succ w =>
      cases i using Fin.cases with
      | zero => rfl
      | succ i =>
        have e : i.succ.castLE le = (i.castLE (Nat.le_of_succ_le_succ le)).succ := rfl
        rw [e,Digit.binary,Digit.binary,Fin.cons_succ,Fin.cons_succ]
        exact ih _ _ _

def shrink (le : d ≤ w) : Fin (d+d) → Fin (w+w) :=
  Fin.addCases (fun i => (i.castLE le).castAdd w) (fun i => Fin.natAdd w (i.castLE le))

theorem shrink_pair (le : d ≤ w) (r c : ℕ) :
    pair w r c ∘ shrink le = pair d r c := by
  funext i
  cases i using Fin.addCases <;> simp only [Function.comp_apply,shrink,pair,Fin.addCases_left,Fin.addCases_right,
    Fin.append_left,Fin.append_right,take_bit]

structure Refs (n w : ℕ) where
  zero : Fin n
  low : Word w n
  high : Word w n
  number : Word w n
  base : Word w n

namespace Refs

variable (p : Refs n w)

structure Loaded (x : Bits n) (R : Row) : Prop where
  zero : x p.zero = false
  lo : value (x ∘ p.low) = R.low
  hi : value (x ∘ p.high) = R.high
  row : value (x ∘ p.number) = R.number
  base : value (x ∘ p.base) = R.base

def push (le : d ≤ w) (t : Word w n) : Job n (d+d) :=
  let P := guard p.zero p.low p.high t
  let j := payload P p.zero p.number p.base t
  ⟨cost w,j.program,j.output ∘ shrink le⟩

def pull (le : d ≤ w) (r c : Word d n) : Job n w :=
  let P := Test.same (.nil : Program n 0) p.zero p.number (Operands.pad p.zero r le)
  let j := payload P p.zero p.number p.base (Operands.pad p.zero c le)
  ⟨cost w,j.program,j.output ∘ Fin.natAdd w⟩

variable (le : d ≤ w) {x : Bits n} {R : Row} (L : p.Loaded x R)
include L in
theorem push_ok (t : Word w n) (T : ℕ) (q : Cell) (ht : value (x ∘ t) = T)
    (E : Prop) [Decidable E] (iff : R.Hit T ↔ E)
    (hr : E → R.number = q.1) (hc : E → R.base = T + q.2) :
    (p.push le t).program.answer (p.push le t).output x =
      if E then pair d q.1 q.2 else fun _ => false := by
  let P := guard p.zero p.low p.high t
  have eq : P.values x (Test.flag n 0 w) = true ↔ E := by
    unfold P
    rw [guarded _ _ _ _ x L.zero,L.lo,L.hi,ht]
    exact iff
  let j := payload P p.zero p.number p.base t
  change j.program.answer j.output x ∘ shrink le = _
  rw [payload_at _ _ _ _ _ (guard_keeps _ _ _ _) x L.zero q.1 q.2 E eq
    (fun e => L.row.trans (hr e)) (fun e => by rw [L.base,ht,hc e])]
  split
  · exact shrink_pair _ _ _
  · rfl

include L in
theorem pull_ok (r c : Word d n) (q : Cell) (T : ℕ)
    (hr : value (x ∘ r) = q.1) (hc : value (x ∘ c) = q.2)
    (E : Prop) [Decidable E] (iff : R.number = q.1 ↔ E) (he : E → R.base = T + q.2) :
    (p.pull le r c).program.answer (p.pull le r c).output x =
      if E then Digit.binary w T else fun _ => false := by
  have pad (u : Word d n) : value (x ∘ Operands.pad p.zero u le) = value (x ∘ u) :=
    Operands.pad_read (.nil : Program n 0) p.zero u le x L.zero
  let P := Test.same (.nil : Program n 0) p.zero p.number (Operands.pad p.zero r le)
  have eq : P.values x (Test.flag n 0 w) = true ↔ E := by
    unfold P
    rw [equal _ _ _ x L.zero,L.row,pad,hr,iff]
  let j := payload P p.zero p.number p.base (Operands.pad p.zero c le)
  change j.program.answer j.output x ∘ Fin.natAdd w = _
  rw [payload_at _ _ _ _ _ (Test.keeps _ _ _ _) x L.zero R.number T E eq
    (fun _ => L.row) (fun e => by rw [L.base,pad,hc,he e,add_comm])]
  split
  · funext i; simp only [pair,Function.comp_apply,Fin.append_right]
  · rfl

end Refs
end Fourier.Staircase.Peel.Box
