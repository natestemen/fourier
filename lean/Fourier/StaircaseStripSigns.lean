import Fourier.StaircaseStripSign
import Fourier.StaircaseStripReuse

/-!
# A single scratch area for all factors of the rank sign

The sampler releases its Boolean tape before the phase pass. All
comparisons use that same space. No rank or expanded word is recorded.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Sign
open CliffordT CliffordT.Boolean CliffordT.Rotation Particle FiniteExterior Strip

variable {n u c r q k : ℕ}

theorem padded (x : Bits n) (h : n ≤ n+u+1) :
    Digit.ket u x false = Exterior.Batch.ket (Source.pad h x) := by
  rw [Digit.ket,Exterior.Batch.ket,EuclideanSpace.basisFun_apply]
  have eq : join (fresh u x) (fun _ => false) = Source.pad h x := by
    funext i
    cases i using Fin.lastCases with
    | last => simp [Source.pad]
    | cast j => rw [join_old]; rfl
  rw [eq]

theorem apply_one (t : Tests n c 1) (hc : n+c ≤ n+u+1) (x : Bits n) :
    eval (t.word hc) (Digit.ket u x false) =
      sign (t.tape.values x (t.out 0)) • Digit.ket u x false := by
  have fit : n ≤ n+u+1 := by omega
  rw [padded x fit,t.basis _ fit]
  simp

def chain : {r : ℕ} → (Fin r → Circuit q) → Circuit q
  | 0,_ => []
  | _+1,f => chain (fun i => f i.succ) ++ f 0

theorem chain_price (f : Fin r → Circuit q) (hf : ∀ i, (f i).length ≤ k) :
    (chain f).length ≤ r*k := by
  induction r with
  | zero => simp [chain]
  | succ r ih =>
    rw [chain,List.length_append,Nat.succ_mul]
    exact Nat.add_le_add (ih _ fun i => hf i.succ) (hf 0)

theorem diagonal (f : Fin r → Circuit q) (v : State q) (g : Fin r → ℂ)
    (h : ∀ i, eval (f i) v = g i • v) : eval (chain f) v = (∏ i, g i) • v := by
  induction r with
  | zero => simp [chain]
  | succ r ih =>
    rw [chain,eval_append,Fin.prod_univ_succ]
    rw [ih (fun i => f i.succ) (fun i => g i.succ) (fun i => h i.succ),map_smul,h,smul_smul,
      mul_comm]

theorem enough (a : Plan) : Ports.size a.d ≤ Sample.work a := by
  apply le_trans _ (Sample.shared a)
  unfold Ports.size
  omega

structure Bus (n r d : ℕ) where
  z : Fin n
  s : Fin n
  lo : Fin r → Fin n
  hi : Fin r → Arithmetic.Word (d+1) n
  next : Arithmetic.Word (d+1) n

namespace Bus

variable {d : ℕ} (P : Bus n r d)

def probe (i : Fin r) : Ports n d := ⟨P.z,P.s,P.lo i,P.hi i,P.next⟩
def initial : Tests n 1 1 :=
  ⟨Program.nil.snoc (.and P.s (P.next (Fin.last d))),fun _ => Fin.last n⟩

theorem mode (x : Bits n) :
    P.initial.tape.values x (P.initial.out 0) = (x P.s && x (P.next (Fin.last d))) :=
  Program.values_new _ _ _

theorem top (x : Bits n) (t : ℕ) (e : x ∘ P.next = Digit.binary (d+1) (t+2^d))
    (g : t < 2^d) : x (P.next (Fin.last d)) = true := by
  have eq : Compare.value (x ∘ P.next) = t+2^d := by
    rw [e,Digit.binary_value _ _ (by rw [pow_succ]; omega)]
  have lt := Compare.value_lt ((x ∘ P.next) ∘ Fin.castSucc)
  rw [Arithmetic.value_last,Function.comp_apply] at eq
  cases ev : x (P.next (Fin.last d))
  · rw [ev] at eq
    simp at eq
    omega
  · rfl

def circuit (room : Ports.size d ≤ u) : Circuit (n+u+1) :=
  chain (fun i => (P.probe i).test.word (by omega)) ++ P.initial.word (by omega)

theorem price (room : Ports.size d ≤ u) :
    (P.circuit room).length ≤ r*(30*Ports.size d+1)+31 := by
  rw [circuit,List.length_append]
  exact Nat.add_le_add (chain_price _ fun _ => Tests.price _ _) (P.initial.price _)

structure Ready (x : Bits n) (s : Orientation) (B : Lines r) (i : B.Active) : Prop where
  zero : x P.z = false
  mode : x P.s = vertical s
  low : ∀ j, x (P.lo j) = decide ((B.lo j+2^d)%2 = 1)
  high : ∀ j, x ∘ P.hi j = Digit.binary (d+1) (B.hi j+2^d)
  next : x ∘ P.next = Digit.binary (d+1) (B.hi i.val+2^d)
  grid : ∀ j, B.hi j < 2^d

theorem correct (room : Ports.size d ≤ u) (x : Bits n) (s : Orientation)
    {B : Lines r} (i : B.Active) (h : P.Ready x s B i) {w : Fin k → ℕ} (z : B.Lists w) :
    eval (P.circuit room) (Digit.ket u x false) =
      ((s.phase ^ (z.rank i).val : ℝ) : ℂ) • Digit.ket u x false := by
  have step (j : Fin r) : eval ((P.probe j).test.word (q := n+u+1) (by omega))
      (Digit.ket u x false) =
      (Lines.factor s (B.hi i.val) (B.lo j) (B.hi j) : ℂ) • Digit.ket u x false := by
    rw [apply_one,(P.probe j).certified x s _ _ _ (B.le j) h.zero h.mode (h.low j)
      (h.high j) h.next (h.grid j) (h.grid _)]
  have e : sign (P.initial.tape.values x (P.initial.out 0)) = (s.phase:ℂ) := by
    rw [P.mode,h.mode,P.top x _ h.next (h.grid _)]
    cases s <;> simp [sign,vertical,Orientation.phase]
  rw [circuit,eval_append,diagonal _ _ _ step,
    map_smul,apply_one,e,smul_smul,mul_comm,← Complex.ofReal_prod,← Complex.ofReal_mul,
    Lines.rank_sign z]

end Bus
end Fourier.Staircase.Peel.Sign
