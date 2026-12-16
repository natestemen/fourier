import Fourier.FmmPacked

/-!
# Paired, fixed-size tree control programs

At each probability digit the parent gather and its left child gather
share the input tape, addressing every request in parallel. The public
workspace is independent of both the digit and the dictionary data.
Only refs to the requested word are passed to the rotation logic.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
variable {n k l : ℕ} (P : Program n k) (z : Fin (n+k))

def idle : (m : ℕ) → Program n (k+m)
  | 0 => P
  | m+1 =>
    let u := lift (Nat.le_add_right k m) z
    (idle m).snoc (.xor u u)

theorem idle_keeps (m : ℕ) : Keeps P (idle P z m) := by
  induction m with
  | zero => exact keeps_refl _
  | succ m ih => exact ih.trans (keeps_snoc _ _) (Nat.le_add_right _ _)

def fillTo (e : k ≤ l) : Program n l :=
  (Nat.add_sub_of_le e) ▸ (idle P z (l-k))

theorem fillTo_keeps (e : k ≤ l) : Keeps P (fillTo P z e) := by
  have aux (m s : ℕ) (f : k+m = s) : Keeps P (f ▸ (idle P z m) : Program n s) := by
    subst s; exact idle_keeps _ _ _
  exact aux _ _ (Nat.add_sub_of_le e)

end Fourier.CliffordT.Boolean.Arithmetic

namespace Fourier.Fmm.Rect.Bank
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior
variable {n k h d b g : ℕ} (B : Bank n k h d b) (side : Bool)
  (addr : Fin (2^h) → Word g (n+k)) (j : Fin (d+1))

def leftBank : Bank n k h d b :=
  { B with future := fun i => Function.update (B.future i) j B.z }

def oneCash (g h d b k : ℕ) := k + bill g h d b
def twoCash (g h d b k : ℕ) := oneCash g h d b (oneCash g h d b k)

def lane (r : ℕ) : Ports (Fin (2^h) × Fin b) n (oneCash g h d b k) :=
  let u := B.run side r addr
  let e := B.run_price side r addr
  ⟨fillTo u.tape (lift (B.run_ge side r addr) B.z) e,
    fun i => lift e (u.output (i.1.val,i.2))⟩

theorem lane_keeps (r : ℕ) : Keeps B.tape (B.lane side addr r).tape :=
  (B.run_keeps side r addr).trans (fillTo_keeps _ _ (B.run_price side r addr)) (B.run_ge side r addr)

theorem lane_correct (r : ℕ) (x : Bits n) (i : Fin (2^h)) :
    value (fun u => (B.lane side addr r).bits x (i,u)) =
      value (fun u => (B.run side r addr).bits x (i.val,u)) := by
  apply congrArg value
  funext u
  exact (fillTo_keeps (B.run side r addr).tape (lift (B.run_ge side r addr) B.z)
    (B.run_price side r addr)).use (B.run_price side r addr) x _

theorem oneCash_ge (g h d b k : ℕ) : k ≤ oneCash g h d b k := Nat.le_add_right _ _

def after : Bank n (oneCash g h d b k) h d b :=
  (B.leftBank j).inheritTape (oneCash_ge _ _ _ _ _) (B.lane side addr (j.val+1)).tape

def afterAddr (addr : Fin (2^h) → Word g (n+k)) (d b : ℕ) :=
  fun i => lift (oneCash_ge g h d b k) ∘ addr i

def second := (B.after side addr j).lane side (afterAddr addr d b) j.val

theorem second_keeps : Keeps (B.lane side addr (j.val+1)).tape (B.second side addr j).tape :=
  (B.after side addr j).lane_keeps _ _ _

theorem both_keeps : Keeps B.tape (B.second side addr j).tape :=
  (B.lane_keeps side addr _).trans (B.second_keeps side addr j) (oneCash_ge _ _ _ _ _)

theorem twoCash_ge (g h d b k : ℕ) : k ≤ twoCash g h d b k :=
  (oneCash_ge _ _ _ _ _).trans (oneCash_ge _ _ _ _ _)

def parent (i : Fin (2^h)) : Word b (n+twoCash g h d b k) :=
  fun u => lift (oneCash_ge g h d b (oneCash g h d b k))
    ((B.lane side addr (j.val+1)).output (i,u))

def child (i : Fin (2^h)) : Word b (n+twoCash g h d b k) :=
  fun u => (B.second side addr j).output (i,u)

theorem parent_read (x : Bits n) (i : Fin (2^h)) :
    read (B.second side addr j).tape (B.parent side addr j i) x =
      value (fun u => (B.run side (j.val+1) addr).bits x (i.val,u)) := by
  refine Eq.trans ?_ (B.lane_correct side addr (j.val+1) x i)
  exact congrArg value (funext fun u => (B.second_keeps side addr j).use _ x _)

theorem child_read (x : Bits n) (i : Fin (2^h)) :
    read (B.second side addr j).tape (B.child side addr j i) x =
      value (fun u => ((B.after side addr j).run side j.val (afterAddr addr d b)).bits x (i.val,u)) :=
  (B.after side addr j).lane_correct _ _ _ _ _

variable {a : Plan}

def controls (B : Bank n k h a.d a.R) (side : Bool) (addr : Fin (2^h) → Word g (n+k))
    (i : Fin (2^h)) : Tree.Lookup a n (a.d+1) (twoCash g h a.d a.R k) where
  table j := (B.second side addr j).tape
  enable _ := lift (twoCash_ge _ _ _ _ _) B.one
  left j := Operands.pad (lift (twoCash_ge _ _ _ _ _) B.z) (B.child side addr j i) (by omega)
  parent j := Operands.pad (lift (twoCash_ge _ _ _ _ _) B.z) (B.parent side addr j i) (by omega)

end Fourier.Fmm.Rect.Bank
