import Fourier.StaircaseSwitchTableau
import Fourier.StaircaseSwitchCost
import Fourier.BenesYoung

/-!
# A coherent bank of adjacent Young switches

One wire map and one scratch allocation suffice for every switch.
The Boolean controls, all spectators, and the tableau shape can be in
superposition. The ideal transformation is a product in the canonical
representation, with no loss proportional to the number of branches.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Switch.Bank
open CliffordT Rotation Synthesis Contents Young Young.Cut.Panel
open RectangleSchedule.UnitGrid.Chunks.Binary

abbrev Values (r N : ℕ) := (x : Bits r) → (μ : Shape N) → Tableau μ → ℂ

structure Link (r N : ℕ) where
  control : Fin r
  i : Fin N
  j : Fin N
  adj : i.val+1 = j.val

variable {r N : ℕ} (n t : ℕ) (K : Routine) (s : Link r N)

abbrev wires (n t r N : ℕ) := r + width n N + Pair.tape (sizeBits n) t + 1

def build {d : ℕ} (z : Bits r → (μ : Shape N) → Tableau μ → State d)
    (v : Values r N) : State d := ∑ x, ∑ μ, ∑ T, v x μ T • z x μ T

abbrev encode (v : Values r N) : State (r + width n N + Pair.tape (sizeBits n) t + 1) :=
  build (fun x _ T => Table.record n t x T.box) v

def act (g : Bits r → GroupN N) (v : Values r N) : Values r N :=
  fun x μ => acts μ (g x) (v x μ)

theorem act_id (v : Values r N) : act (fun _ => 1) v = v :=
  funext fun _ => funext fun _ => Benes.identity _

theorem act_mul (g h : Bits r → GroupN N) (v : Values r N) :
    act (fun x => g x * h x) v = act g (act h v) :=
  funext fun _ => funext fun _ => acts_mul _ _ _

def Link.perm (s : Link r N) (x : Bits r) : GroupN N :=
  if x s.control then Equiv.swap s.i s.j else 1

abbrev Link.pair (n : ℕ) (s : Link r N) := Table.device n s.control s.adj

private theorem extend {d : ℕ} (U : Unitary d)
    (z : Bits r → (μ : Shape N) → Tableau μ → State d)
    (h : ∀ x (μ : Shape N) (T : Tableau μ), Table.Column s.control s.i s.j U z x T)
    (v : Values r N) :
    U (build z v) = build z (act s.perm v) := by
  unfold Table.Column at h
  simp only [build,map_sum,map_smul,h]
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun μ _ => ?_
  cases hx : x s.control
  · simp [act,Link.perm,hx,Benes.identity]
  · simp only [hx,if_true,act,Link.perm,acts,representation_swap _ _ _ s.adj,
      Finset.smul_sum,Finset.sum_smul,smul_smul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro S _
    exact Finset.sum_congr rfl fun T _ => by rw [mul_comm]

include K in
theorem action (cap : N ≤ n) (v : Values r N) :
    (Table.device n s.control s.adj).exactGate t
      (build (fun x _ T => Table.record n t x T.box) v) =
      build (fun x _ T => Table.record n t x T.box) (act s.perm v) := by
  have h := @Table.controlled r N n s.control s.i s.j s.adj
  have full := @extend r N s (r + width n N + Pair.tape (sizeBits n) t + 1)
    ((Table.device n s.control s.adj).exactGate t)
    (fun x _ T => Table.record n t x T.box)
    (fun x μ T => @h μ K t cap x T) v
  exact full

def product : List (Link r N) → Bits r → GroupN N
  | [], _ => 1
  | a :: as, x => product as x * a.perm x

def program (ls : List (Link r N)) : Circuit (wires n t r N) :=
  ls.flatMap fun a => (a.pair n).circuit K t

def target : List (Link r N) → Unitary (wires n t r N)
  | [] => LinearIsometryEquiv.refl ℂ _
  | a :: as => ((a.pair n).exactGate t).trans (target as)

variable (ls : List (Link r N))

include K in
theorem target_eq (cap : N ≤ n) (v : Values r N) :
    target n t ls (encode n t v) = encode n t (act (product ls) v) := by
  induction ls generalizing v with
  | nil => exact (congrArg (encode n t) (act_id v)).symm
  | cons a as ih =>
    change target n t as ((a.pair n).exactGate t (encode n t v)) = _
    unfold Link.pair encode
    rw [action n t K a cap v]
    have h := ih (act a.perm v)
    rw [← act_mul] at h
    exact h

private theorem combine {d : ℕ} {g f : Circuit d} {U V : Unitary d} {δ η : ℝ}
    (a : Close g U δ) (b : Close f V η) : Close (g ++ f) (U.trans V) (δ+η) := by
  intro x
  rw [eval_append,add_mul]
  apply (dist_triangle _ (eval f (U x)) _).trans
  rw [(eval f).isometry.dist_eq]
  exact add_le_add (a x) ((b _).trans_eq (by rw [U.norm_map]))

theorem accuracy : Close (program n t K ls) (target n t ls) (ls.length * tol t) := by
  induction ls with
  | nil => intro x; simp [program,target]
  | cons a as ih =>
    rw [List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm]
    exact combine ((a.pair n).closes K t) ih

theorem length :
    (program n t K ls).length ≤
      ls.length * ((67000 + K.slotCoefficient) * (sizeBits n+t+4)^5) := by
  induction ls with
  | nil => simp [program]
  | cons a as ih =>
    rw [List.length_cons,Nat.succ_mul,add_comm]
    exact (List.length_append (as := (a.pair n).circuit K t)
      (bs := program n t K as)).le.trans (Nat.add_le_add ((a.pair n).gate_bound K t) ih)

theorem product_append (ms : List (Link r N)) (x : Bits r) :
    product (ls ++ ms) x = product ms x * product ls x := by
  induction ls with
  | nil => simp [product]
  | cons a as ih => simp only [List.cons_append,product,ih,mul_assoc]

/-- The j-th adjacent pair reads the switch bit indexed by its even endpoint. -/
def bank {b : ℕ} (a : ℕ) (fit : a+b ≤ N) (ref : Fin b → Fin r) :
    ℕ → List (Link r N)
  | 0 => []
  | j+1 => bank a fit ref j ++
    if h : j < b/2 then
      [⟨ref (Benes.even ⟨j,h⟩),⟨a+2*j,by omega⟩,⟨a+2*j+1,by omega⟩,rfl⟩]
    else []

variable {a b : ℕ} (fit : a+b ≤ N) (ref : Fin b → Fin r)

theorem size (j : ℕ) (hj : j ≤ b/2) : (bank a fit ref j).length = j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [bank,dif_pos (by omega),List.length_append,ih (by omega)]
    rfl

theorem perm (j : ℕ) (x : Bits r) :
    product (bank a fit ref j) x = Benes.put a fit (Benes.Good.layers (x ∘ ref) j) := by
  induction j with
  | zero => simp [bank,product,Benes.Good.layers]
  | succ j ih =>
    rw [bank,product_append,ih,Benes.Good.layers,map_mul,Benes.Good.stage]
    split
    · rename_i h
      rw [product,product,one_mul,← Benes.Switch.shift_perm]
      rfl
    · rw [product,map_one]

end Fourier.Staircase.Switch.Bank
