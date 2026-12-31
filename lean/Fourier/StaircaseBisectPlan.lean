import Fourier.StaircaseBisectTape

/-!
# The public bisection tree

Only the switches of a bounded-width frame are flattened. Larger
frames preserve both gather occurrences, and a panel at a gather
split remains a single request for an exchange of two known intervals.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank

variable {r N a b : ℕ}

inductive Tree (r N : ℕ) where
  | bank (ls : List (Link r N))
  | panel (c : Fin r) (d x y : ℕ) (fit : d+(x+y) ≤ N) (back : Bool)
  | seq (l r' : Tree r N)
  | frame (c : Call) (t : Tree r N)

def translate (N : ℕ) (f : Fourier.Frame) : Call :=
  ⟨match f.kind with
   | .action => .perm
   | .gather => .gather
   | .panel => .exchange
   | .grid => .fourier, f.width, N⟩

def Tree.kids : Tree r N → List Call
  | .bank _ => []
  | .panel _ _ x y _ _ => [exchangeCall x y N]
  | .seq l t => l.kids ++ t.kids
  | .frame c _ => [c]

def Tree.localCount : Tree r N → ℕ
  | .bank ls => ls.length
  | .panel .. | .frame .. => 0
  | .seq l t => l.localCount + t.localCount

/-- The exact permutation at the given control string. -/
def Tree.perm : Tree r N → Bits r → GroupN N
  | .bank ls => product ls
  | .panel c d x y fit back => product (links c (.panel d x y fit back))
  | .seq l t => fun u => t.perm u * l.perm u
  | .frame _ t => t.perm

def single (c : Fin r) : Benes.Gate N → Tree r N
  | .adjacent s => .bank (links c (.adjacent s))
  | .panel d x y fit back => .panel c d x y fit back

def isPanel : Fourier.Kind → Bool
  | .panel => true
  | _ => false

def plan (ref : ℕ → Fin r) : Benes.Program N → Tree r N
  | .empty => .bank []
  | .gate g => single (ref 0) g
  | .seq p q => .seq (plan ref p) (plan (fun i => ref (p.primitives+i)) q)
  | .call f p =>
    if isPanel f.kind then plan ref p else
    .frame (translate N f) (if f.width < M then .bank (flatten ref p) else plan ref p)

theorem plan_eq (u : Bits r) (ref : ℕ → Fin r) (p : Benes.Program N)
    (h : Loaded u ref (settings p)) :
    (plan ref p).perm u = p.perm := by
  induction p generalizing ref with
  | empty => rfl
  | gate g =>
    have same : (single (ref 0) g).perm = product (links (ref 0) g) := by cases g <;> rfl
    rw [plan,same,links_eq _ u g h.gate]; rfl
  | seq p q hs ht =>
    simp only [plan,Tree.perm,hs _ h.split.1,ht _ h.split.2,Benes.Program.perm]
  | call f p ih =>
    rw [plan,Benes.Program.perm]
    split
    · exact ih _ h
    rw [Tree.perm]
    split
    · exact flatten_eq _ _ _ h
    exact ih _ h

theorem plan_clear (ref : ℕ → Fin r) (p : Benes.Program N) :
    plan ref p.clear = plan ref p := by
  induction p generalizing ref with
  | empty => rfl
  | gate g => cases g <;> rfl
  | seq p q hs ht => rw [Benes.Program.clear,plan,plan,clear_size,hs,ht]
  | call f p ih => rw [Benes.Program.clear,plan,plan,flatten_clear,ih]

/-- No dependence on the controlling permutation, including the
locations of recursive calls and the order of inverse operations. -/
theorem common (ref : ℕ → Fin r) (fit : a+b ≤ N) (g h : GroupN b) :
    plan ref (Benes.actionAt a fit g) = plan ref (Benes.actionAt a fit h) := by
  rw [← plan_clear ref (Benes.actionAt a fit g),
    Benes.action_public g fit h,plan_clear]

theorem action (u : Bits r) (ref : ℕ → Fin r) (fit : a+b ≤ N) (g : GroupN b)
    (ready : Loaded u ref (settings (Benes.actionAt a fit g))) :
    (plan ref (Benes.actionAt a fit 1)).perm u = Benes.put a fit g := by
  rw [common ref fit 1 g,plan_eq _ _ _ ready]
  exact (Benes.action_exact g fit).1

theorem action_size (fit : a+b ≤ N) (g : GroupN b) (m : ℕ) (hb : b ≤ m) :
    (settings (Benes.actionAt a fit g)).length ≤ 3*b*(sizeBits m) := by
  rw [size]
  refine (Benes.action_primitives g fit).trans (Nat.mul_le_mul_left _ ?_)
  have h : Nat.clog 2 b ≤ Layout.ceilLog (m+1) :=
    Nat.clog_le_of_le_pow ((hb.trans (Nat.le_succ _)).trans (Layout.ceilLog_cover _))
  unfold sizeBits
  omega

end Fourier.Staircase.Bisection
