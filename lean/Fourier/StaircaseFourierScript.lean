import Fourier.StaircaseFourierSpace
import Fourier.StaircaseFourierOutput

/-!
# Shared forward and inverse descriptions of the Fourier call

A script fixes literal local gates and the two ideal images of each
child. The trace is about emission and child requests alone. Reversing
a call reverses the order, requires the adjoint child requests, and
emits the actual inverses of the local words.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform
open CliffordT

variable {m p b q g t r w : ℕ} {P : Machine.Program} {spec : Requests m q}

abbrev Image (m q : ℕ) := Logical m →ₗᵢ[ℂ] State q

def undo {a b : Image m q} (job : Slot a b) : Slot b a where
  word := CliffordT.reverse job.word
  error := job.error
  nonneg := job.nonneg
  clean := by
    intro x
    rw [eval_reverse,← (eval job.word).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply,
      dist_comm]
    exact job.clean x

inductive Script (p : ℕ) : Image m q → Image m q → Type where
  | pass (a) : Script p a a
  | gates {a b : Image m q} (job : Slot a b) (count : ℕ)
      (ok : job.error ≤ (count:ℝ)*tol (localBits m p (slots m))) : Script p a b
  | child (c : Call) (a b : Image m q) : Script p a b
  | join {a b z : Image m q} (left : Script p a b) (right : Script p b z) : Script p a z

namespace Script
variable {a b z : Image m q}

def calls : {a b : Image m q} → Script p a b → List Call
  | _,_,.pass _ | _,_,.gates .. => []
  | _,_,.child c .. => [c]
  | _,_,.join f h => calls f ++ calls h

def length : {a b : Image m q} → Script p a b → ℕ
  | _,_,.pass _ | _,_,.child .. => 0
  | _,_,.gates job .. => job.word.length
  | _,_,.join f h => length f + length h

def count : {a b : Image m q} → Script p a b → ℕ
  | _,_,.pass _ | _,_,.child .. => 0
  | _,_,.gates _ j _ => j
  | _,_,.join f h => count f + count h

def adjoint : {a b : Image m q} → Script p a b → Script p b a
  | _,_,.pass a => .pass a
  | _,_,.gates job j h => .gates (undo job) j h
  | a,b,.child c _ _ => .child c b a
  | _,_,.join f h => .join (adjoint h) (adjoint f)

theorem adjoint_calls (F : Script p a b) : F.adjoint.calls = F.calls.reverse := by
  induction F <;> simp_all [adjoint,calls]

theorem adjoint_length (F : Script p a b) : F.adjoint.length = F.length := by
  induction F <;> simp_all [adjoint,length,undo,reverse_length,Nat.add_comm]

theorem adjoint_count (F : Script p a b) : F.adjoint.count = F.count := by
  induction F <;> simp_all [adjoint,count,Nat.add_comm]

inductive Trace (P : Machine.Program) (spec : Requests m q) {p : ℕ} :
    {a b : Image m q} → Script p a b → Machine.Config → Machine.Config → ℕ → ℕ → Prop where
  | pass {a i} : Trace P spec (.pass a) i i 0 0
  | gates {a b : Image m q} {job : Slot a b} {i o t j ok}
      (run : Machine.Run P i o (job.word.map Machine.token) t) :
      Trace P spec (.gates job j ok) i o t 0
  | child {c a b i o w} (req : spec c ⟨i,a⟩ ⟨o,b⟩ w) :
      Trace P spec (.child c a b) i o 0 w
  | join {a b z : Image m q} {f : Script p a b} {h : Script p b z} {i j o t u w v}
      (left : Trace P spec f i j t w) (right : Trace P spec h j o u v) :
      Trace P spec (.join f h) i o (t+u) (max w v)

theorem Trace.body {F : Script p a b} {i o : Machine.Config} (trace : Trace P spec F i o t w) :
    Body P spec p (slots m) ⟨i,a⟩ ⟨o,b⟩ F.calls F.length t F.count w := by
  induction trace with
  | pass => exact .done _
  | @gates a b job i o t j ok run =>
    exact Body.piece (P := P) (p := p) (r := slots m) (j := j)
      (a := ⟨i,a⟩) (b := ⟨o,b⟩) job run ok (.done _)
  | child req => simpa [calls,count,length] using Body.invoke req (Body.done (P := P)
      (p := p) (r := slots m) _)
  | join _ _ left right => exact left.append right

end Script
end Fourier.Staircase.Transform
