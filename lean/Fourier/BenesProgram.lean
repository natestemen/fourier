import Fourier.BenesAction
import Fourier.FrameOrder

/-!
# Chronological interval programs for ideal routing

The only leaves are controlled adjacent generators and stable panel
exchanges. Frame delimiters keep the actual child order, including
repeated calls to the same public width. Reversal inverts every
panel and reverses both the operations and their child lists.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut Equiv

inductive Gate (N : ℕ)
  | adjacent (s : Switch N)
  | panel (a x y : ℕ) (fit : a+(x+y) ≤ N) (inverse : Bool)

namespace Gate
variable {N : ℕ}

def perm : Gate N → GroupN N
  | adjacent s => s.perm
  | panel a x y fit back =>
    if back then (put a fit (exchange x y))⁻¹ else put a fit (exchange x y)

def adj : Gate N → Gate N
  | adjacent s => adjacent s
  | panel a x y fit back => panel a x y fit (!back)

def clear : Gate N → Gate N
  | adjacent s => adjacent {s with enabled := false}
  | panel a x y fit back => panel a x y fit back

def Within (a n : ℕ) : Gate N → Prop
  | adjacent s => a ≤ s.a.val ∧ s.b.val < a+n
  | panel d x y _ _ => a ≤ d ∧ d+(x+y) ≤ a+n

theorem adj_perm (p : Gate N) : p.adj.perm = p.perm⁻¹ := by
  cases p with
  | adjacent s => simp only [adj,perm,Switch.perm]; split <;> simp
  | panel a x y fit back => cases back <;> simp [adj,perm]

theorem adj_clear (p : Gate N) : p.adj.clear = p.clear.adj := by cases p <;> rfl

theorem adj_within {a n : ℕ} (p : Gate N) : p.adj.Within a n ↔ p.Within a n := by
  cases p <;> rfl

end Gate

inductive Program (N : ℕ)
  | empty
  | gate (p : Gate N)
  | seq (p q : Program N)
  | call (f : Frame) (p : Program N)

namespace Program
variable {N a n d b : ℕ}

def perm : Program N → GroupN N
  | empty => 1
  | gate p => p.perm
  | seq p q => q.perm * p.perm
  | call _ p => p.perm

def calls : Program N → List Frame
  | empty | gate _ => []
  | seq p q => p.calls ++ q.calls
  | call f _ => [f]

def adj : Program N → Program N
  | empty => empty
  | gate p => gate p.adj
  | seq p q => seq q.adj p.adj
  | call f p => call f p.adj

def clear : Program N → Program N
  | empty => empty
  | gate p => gate p.clear
  | seq p q => seq p.clear q.clear
  | call f p => call f p.clear

def Valid : Program N → Prop
  | empty | gate _ => True
  | seq p q => p.Valid ∧ q.Valid
  | call f p => 0 < f.width ∧ Children f p.calls ∧ p.Valid

def Within (a n : ℕ) : Program N → Prop
  | empty => True
  | gate p => p.Within a n
  | seq p q => p.Within a n ∧ q.Within a n
  | call _ p => p.Within a n

def localCount : Program N → ℕ
  | empty => 0
  | gate _ => 1
  | seq p q => p.localCount + q.localCount
  | call _ _ => 0

theorem adj_perm (p : Program N) : p.adj.perm = p.perm⁻¹ := by
  induction p <;> simp_all [adj,perm,Gate.adj_perm]

theorem adj_calls (p : Program N) : p.adj.calls = p.calls.reverse := by
  induction p <;> simp_all [adj,calls]

theorem adj_clear (p : Program N) : p.adj.clear = p.clear.adj := by
  induction p <;> simp_all [adj,clear,Gate.adj_clear]

theorem adj_count (p : Program N) : p.adj.localCount = p.localCount := by
  induction p <;> simp_all [adj,localCount,Nat.add_comm]

theorem Valid.adj {p : Program N} (v : p.Valid) : p.adj.Valid := by
  induction p with
  | empty | gate => trivial
  | seq p q a b => exact ⟨b v.2,a v.1⟩
  | call f p ih =>
    rw [Program.adj,Valid,adj_calls]
    exact ⟨v.1,v.2.1.reverse,ih v.2.2⟩

theorem adj_within (p : Program N) : p.adj.Within a n ↔ p.Within a n := by
  induction p <;> simp_all [adj,Within,Gate.adj_within,and_comm]

theorem Within.mono {p : Program N} (v : p.Within a n) (lo : d ≤ a) (hi : a+n ≤ d+b) :
    p.Within d b := by
  induction p with
  | empty => trivial
  | gate p => cases p <;> simp only [Within,Gate.Within] at * <;> omega
  | seq p q l r => exact ⟨l v.1,r v.2⟩
  | call f p ih => exact ih v

end Program
end Fourier.Benes
