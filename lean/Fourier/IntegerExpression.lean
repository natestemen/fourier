import Fourier.BooleanRing

/-!
# Compiling shared integer expressions

The syntax has a lexical binding constructor. Its right subexpression
can refer to the left result any number of times using the newest slot.
The compiler evaluates that result exactly once. The register map and
the tape bound are constructive and do not depend on input values.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.RingTape

inductive Term : Type → Type 1 where
  | var : α → Term α
  | lit : ℤ → Term α
  | op : Op → Term α → Term α → Term α
  | bind : Term α → Term (Option α) → Term α

variable {α β : Type} {n k l w : ℕ}

namespace Term

def eval {α : Type} (s : α → ℤ) : Term α → ℤ
  | var i => s i
  | lit v => v
  | op b p q => b.eval (eval s p) (eval s q)
  | bind p q => eval (fun i => i.elim (eval s p) s) q

def ops {α : Type} : Term α → ℕ
  | var _ | lit _ => 0
  | op _ p q => p.ops + q.ops + 1
  | bind p q => p.ops + q.ops

def last {α : Type} (w : ℕ) : Term α → ℕ → ℕ
  | var _,k | lit _,k => k
  | op b p q,k => b.last w (q.last w (p.last w k))
  | bind p q,k => q.last w (p.last w k)

theorem ge (p : Term α) (w k : ℕ) : k ≤ p.last w k := by
  induction p generalizing k with
  | var | lit => exact le_rfl
  | op b p q hp hq => exact ((hp k).trans (hq _)).trans (b.ge _ _)
  | bind p q hp hq => exact (hp k).trans (hq _)

theorem charge (p : Term α) (w k : ℕ) : p.last w k ≤ k + p.ops*(11*w^2) := by
  induction p generalizing k with
  | var | lit => simp [last,ops]
  | op b p q hp hq =>
    rw [last,ops,Nat.add_mul,Nat.add_mul,one_mul]
    exact (b.charge _ _).trans (by have := hp k; have := hq (p.last w k); omega)
  | bind p q hp hq =>
    rw [last,ops,Nat.add_mul]
    exact (hq _).trans (by have := hp k; omega)

def rename {α β : Type} (f : α → β) : Term α → Term β
  | var i => var (f i)
  | lit t => lit t
  | op b p q => op b (p.rename f) (q.rename f)
  | bind p q => bind (p.rename f) (q.rename (Option.map f))

theorem rename_ops (p : Term α) (f : α → β) : (p.rename f).ops = p.ops := by
  induction p generalizing β with
  | var | lit => rfl
  | op b p q hp hq => simp [rename,ops,hp,hq]
  | bind p q hp hq => simp [rename,ops,hp,hq]

theorem rename_eval (p : Term α) (f : α → β) (s : β → ℤ) : (p.rename f).eval s = p.eval (s ∘ f) := by
  induction p generalizing β with
  | var | lit => rfl
  | op b p q hp hq => simp [rename,eval,hp,hq]
  | bind p q hp hq =>
    rw [rename,eval,eval,hq,hp]
    congr 1
    funext i
    cases i <;> rfl

end Term

structure Env (α : Type) (n k w : ℕ) where
  tape : Program n k
  z : Fin (n+k)
  one : Fin (n+k)
  vars : α → Word w (n+k)

namespace Env
variable (C : Env α n k w) (q : Bundle n l w) (h : k ≤ l)

def more : Env α n l w :=
  ⟨q.program,lift h C.z,lift h C.one,fun i => lift h ∘ C.vars i⟩

def newest : Env (Option α) n l w :=
  let D := C.more q h
  ⟨D.tape,D.z,D.one,fun i => i.elim q.digits D.vars⟩

structure Holds (x : Bits n) (s : α → ℤ) : Prop where
  zero : C.tape.values x C.z = false
  one : C.tape.values x C.one = true
  vars : ∀ i, (read C.tape (C.vars i) x:ℤ) ≡ s i [ZMOD 2^w]

variable {C q} {x : Bits n} {s : α → ℤ} (E : C.Holds x s)

theorem Holds.more (E : C.Holds x s) (keep : Keeps C.tape q.program) :
    (C.more q h).Holds x s := by
  refine ⟨(keep.use h x _).trans E.zero,(keep.use h x _).trans E.one,?_⟩
  intro i
  change (read q.program (lift h ∘ C.vars i) x:ℤ) ≡ _ [ZMOD 2^w]
  rw [keep.read]
  exact E.vars i

theorem Holds.newest (E : C.Holds x s) (keep : Keeps C.tape q.program) {v : ℤ}
    (good : (q.number x:ℤ) ≡ v [ZMOD 2^w]) :
    (C.newest q h).Holds x (fun i => i.elim v s) := by
  have D := E.more h keep
  refine ⟨D.zero,D.one,?_⟩
  intro i
  cases i with
  | none => exact good
  | some i => exact D.vars i

end Env

namespace Term

def compile {α : Type} : (p : Term α) → {k : ℕ} → Env α n k w → Bundle n (p.last w k) w
  | var i,_,C => ⟨C.tape,C.vars i⟩
  | lit v,_,C => ⟨C.tape,constant (n := n) C.z C.one w v⟩
  | op b p q,k,C =>
    let u := p.compile C
    let D := C.more u (p.ge w k)
    let v := q.compile D
    let h := q.ge w (p.last w k)
    b.emit v.program (lift h D.z) (lift h ∘ u.digits) v.digits
  | bind p q,k,C =>
    let u := p.compile C
    q.compile (C.newest u (p.ge w k))

theorem preserves (p : Term α) (C : Env α n k w) :
    Keeps C.tape (p.compile C).program := by
  induction p generalizing k with
  | var | lit => exact keeps_refl _
  | op b p q hp hq =>
    let u := p.compile C
    let D := C.more u (p.ge w k)
    let v := q.compile D
    let h := q.ge w (p.last w k)
    exact ((hp C).trans (hq D) (p.ge w k)).trans
      (b.keeps v.program (lift h D.z) (lift h ∘ u.digits) v.digits) ((p.ge w k).trans h)
  | bind p q hp hq =>
    exact (hp C).trans (hq (C.newest (p.compile C) (p.ge w k))) (p.ge w k)

theorem modular (p : Term α) {C : Env α n k w} {x : Bits n} {s : α → ℤ} (E : C.Holds x s) :
    ((p.compile C).number x:ℤ) ≡ p.eval s [ZMOD 2^w] := by
  induction p generalizing k with
  | var i => exact E.vars i
  | lit t => exact constant_mod _ _ _ _ _ _ E.zero E.one
  | op b p q hp hq =>
    let u := p.compile C
    let D := C.more u (p.ge w k)
    let v := q.compile D
    let h := q.ge w (p.last w k)
    have ED : D.Holds x s := E.more (p.ge w k) (p.preserves C)
    have keep : Keeps u.program v.program := q.preserves D
    have hz : v.program.values x (lift h D.z) = false := (keep.use h x D.z).trans ED.zero
    refine (b.modular v.program (lift h D.z) (lift h ∘ u.digits) v.digits x hz).trans ?_
    rw [keep.read]
    exact b.congr (hp E) (hq ED)
  | bind p q hp hq =>
    exact hq (E.newest (p.ge w k) (p.preserves C) (hp E))

end Term
end Fourier.CliffordT.Boolean.Arithmetic.RingTape
