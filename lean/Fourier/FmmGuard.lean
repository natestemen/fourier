import Fourier.FmmPresence

/-!
# Computing the private failure register

Every request checks both source membership and positive partner mass.
The output is a Boolean failure marker and costs one flag bit per slot.
The same circuit covers a padded descriptor, an empty block, and a raw
source outside the encoded labels.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect.Bank

namespace Mark
variable {n k h b : ℕ}

def endAt (k b : ℕ) := k+5*b+5*b+2
theorem ge (k b : ℕ) : k ≤ endAt k b := by unfold endAt; omega

def failed (r s : ℕ) := !(decide (0 < r) && decide (0 < s))

variable (P : Program n k) (z : Fin (n+k)) (r s : Word b (n+k))

def test : Program n (endAt k b) :=
  let p := ripple true P z b (fun _ => z) r
  let e := Nat.le_add_right k (5*b)
  let q := ripple true p.program (lift e z) b (lift e ∘ fun _ => z) (lift e ∘ s)
  let f := Nat.le_add_right (k+5*b) (5*b)
  let u := q.program.snoc (.and (lift f p.flag) q.flag)
  u.snoc (.neg (Fin.last _))

def out (n k b : ℕ) : Fin (n+endAt k b) := Fin.last (n+(k+5*b+5*b+1))

theorem test_keeps : Keeps P (test P z r s) :=
  (((ripple_keeps _ _ _ _ _).trans (ripple_keeps _ _ _ _ _) (Nat.le_add_right k (5*b))).trans
    (keeps_snoc _ _) (by omega)).trans (keeps_snoc _ _) (by omega)

theorem test_correct (x : Bits n) (hz : P.values x z = false) :
    (test P z r s).values x (out n k b) = failed (read P r x) (read P s x) := by
  let p := ripple true P z b (fun _ => z) r
  let e := Nat.le_add_right k (5*b)
  let q := ripple true p.program (lift e z) b (lift e ∘ fun _ => z) (lift e ∘ s)
  let f := Nat.le_add_right (k+5*b) (5*b)
  have kp : Keeps P p.program := ripple_keeps _ _ _ _ _
  have kq : Keeps p.program q.program := ripple_keeps _ _ _ _ _
  have a : p.program.values x p.flag = decide (0 < read P r x) := by
    exact (borrow_lt P z (fun _ => z) r x hz).trans (by rw [read_zeros _ _ _ hz])
  have c : q.program.values x q.flag = decide (0 < read P s x) := by
    exact (borrow_lt p.program (lift e z) (lift e ∘ fun _ => z) (lift e ∘ s) x
      ((kp.use e x _).trans hz)).trans (by rw [kp.read,kp.read,read_zeros _ _ _ hz])
  have mid : (test P z r s).values x (out n k b) =
      !(q.program.values x (lift f p.flag) && q.program.values x q.flag) := by
    let gate := Op.and (lift f p.flag) q.flag
    refine (Program.values_new (q.program.snoc gate) (.neg (Fin.last _)) x).trans ?_
    exact congrArg (!·) (Program.values_new q.program gate x)
  rw [mid,kq.use,a,c,failed]

structure Pairs (n k h b : ℕ) where
  P : Program n k
  z : Fin (n+k)
  root : Fin (2^h) → Word b (n+k)
  source : Fin (2^h) → Word b (n+k)

namespace Pairs
variable (A : Pairs n k h b)

def slot (h i : ℕ) : Fin (2^h) := ⟨i%2^h,Nat.mod_lt _ (by positivity)⟩

def batch : Arithmetic.Batch Unit n k where
  endAt _ l := Mark.endAt l b
  ge _ _ := Mark.ge _ _
  make i l e Q :=
    ⟨test Q (lift e A.z) (lift e ∘ A.root (slot h i)) (lift e ∘ A.source (slot h i)),
      fun _ => out n l b⟩
  keeps _ _ _ _ := test_keeps _ _ _ _

def run := A.batch.compile A.P A.z (2^h)

def output (i : Fin (2^h)) := A.run.output (i.val,())

theorem price : A.batch.size (2^h) ≤ k+2^h*(10*b+2) :=
  Arithmetic.Batch.size_le _ (fun _ _ _ => by change Mark.endAt _ _ ≤ _; unfold Mark.endAt; omega)

theorem correct (x : Bits n) (hz : A.P.values x A.z = false) (i : Fin (2^h)) :
    A.run.tape.values x (A.output i) = failed (read A.P (A.root i) x) (read A.P (A.source i) x) := by
  let spec := fun j (v : Unit → Bool) =>
    v () = failed (read A.P (A.root (slot h j)) x) (read A.P (A.source (slot h j)) x)
  have e : slot h i.val = i := Fin.ext (Nat.mod_eq_of_lt i.isLt)
  have ok : spec i (fun u => A.run.bits x (i.val,u)) := by
    refine A.batch.compile_correct A.P A.z x spec ?_ _ i.isLt
    intro j _ l le Q keep
    exact (test_correct Q (lift le A.z) (lift le ∘ A.root (slot h j))
      (lift le ∘ A.source (slot h j)) x ((keep.use le x _).trans hz)).trans
        (by rw [keep.read,keep.read])
  unfold spec at ok
  rw [e] at ok
  exact ok

end Pairs
end Mark

structure Guard (n k h d b g : ℕ) where
  targets : Rect.Bank n k h d b
  sources : Rect.Bank n k h d b
  same : targets.tape = sources.tape
  addr : Fin (2^h) → Word g (n+k)
  side : Bool

namespace Guard
variable {n k h d b g : ℕ} (G : Guard n k h d b g)

def roots := G.targets.lane G.side G.addr (d+1)
theorem keeps : Keeps G.targets.tape G.roots.tape := G.targets.lane_keeps _ _ _
theorem also : Keeps G.sources.tape G.roots.tape := by rw [←G.same]; exact G.keeps

def lookup := (G.sources.inheritTape (oneCash_ge g h d b k) G.roots.tape).search
    (fun i => lift (oneCash_ge g h d b k) ∘ G.targets.request i)

def pairs : Mark.Pairs n (Gather.Bank.last h (d+1) b (oneCash g h d b k)) h b :=
  let e := Gather.Bank.ge h (d+1) b (oneCash g h d b k)
  ⟨G.lookup.result.tape,lift e (lift (oneCash_ge _ _ _ _ _) G.targets.z),
    fun i j => lift e (G.roots.output (i,j)),fun i => G.lookup.result.reg (Gather.ask i)⟩

def work := G.pairs.batch.size (2^h)
def word : Circuit (n+G.work+2^h) := Reversible.lower (G.pairs.run.tape.oracle le_rfl G.pairs.output)

def price (g h d b : ℕ) := bill g h d b + 50*2^h*(h+1)^2*(d+1+b+1) + 2^h*(10*b+2)

theorem scratch : G.work ≤ k+price g h d b := by
  refine G.pairs.price.trans ?_
  rw [price,←add_assoc,←add_assoc]
  exact Nat.add_le_add_right (Gather.Bank.price _ _ _ _) _

theorem gates : G.word.length ≤ 30*(k+price g h d b)+2^h :=
  (Program.oracle_gates_le _ _ _).trans (by have := G.scratch; unfold work at this; omega)

def marker (x : Bits n) (i : Fin (2^h)) := G.pairs.run.tape.values x (G.pairs.output i)

theorem action (x : Bits n) (y : Bits (2^h)) :
    eval G.word (EuclideanSpace.basisFun _ ℂ (layout G.work x y)) =
      EuclideanSpace.basisFun _ ℂ (layout G.work x (fun i => y i ^^ G.marker x i)) :=
  Program.oracle_basis G.pairs.run.tape le_rfl G.pairs.output x y

theorem marker_eq (x : Bits n) (hz : G.targets.tape.values x G.targets.z = false) (i : Fin (2^h)) :
    G.marker x i = Mark.failed
      (value (fun j => (G.targets.run G.side (d+1) G.addr).bits x (i.val,j)))
      (G.lookup.result.number x (Gather.ask i)) := by
  have e := Gather.Bank.ge h (d+1) b (oneCash g h d b k)
  have h₀ := (G.keeps.use (oneCash_ge _ _ _ _ _) x _).trans hz
  have he := (G.lookup.keeps.use e x _).trans h₀
  refine (G.pairs.correct x he i).trans ?_
  refine congrArg (fun v => Mark.failed v _) ?_
  refine Eq.trans ?_ (G.targets.lane_correct G.side G.addr (d+1) x i)
  exact congrArg value (funext fun j => G.lookup.keeps.use e x _)

end Guard
end Fourier.Fmm
