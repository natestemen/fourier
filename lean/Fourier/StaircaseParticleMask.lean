import Fourier.StaircaseParticleBatch
import Fourier.BatchColumns

/-!
# Batched range tests on the actual signal tape

One reversible Boolean calculation produces all requested signs. A Z
on each output and one inverse restore the shared scratch. In particular
the phase is negative when an odd number of tests fire. A single test
for membership of the whole tuple would give a different operation.
-/

open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open CliffordT CliffordT.Boolean CliffordT.Reversible
open Exterior Exterior.Batch Exterior.Padding
open Fmm.Square.Pulse (mark atLabel)

variable {m c q k N : ℕ} {T Ω X : Type}

def signs (w : Fin k → Fin q) : Circuit q := List.ofFn fun i => .phase (w i) .z

structure Tests (m c k : ℕ) where
  tape : Program m c
  out : Fin k → Fin (m+c)

def Tests.word (z : Tests m c k) (room : m+c ≤ q) : Circuit q :=
  let gs := lower (z.tape.compute room)
  gs ++ signs (fun i => (z.out i).castLE room) ++ reverse gs

theorem Tests.length (z : Tests m c k) (room : m+c ≤ q) :
    (z.word room).length = 2*z.tape.cost + k := by
  simp only [word,List.length_append,signs,List.length_ofFn,reverse_length,
    ← bill_eq_length,Program.compute_bill]
  omega

theorem Tests.price (z : Tests m c k) (room : m+c ≤ q) :
    (z.word room).length ≤ 30*c+k := by
  rw [z.length]
  have := z.tape.cost_le
  omega

noncomputable section

def sign (x : Bool) : ℂ := if x then -1 else 1

theorem signs_basis (w : Fin k → Fin q) (x : Bits q) :
    eval (signs w) (ket x) = (∏ i, sign (x (w i))) • ket x := by
  induction k with
  | zero => simp [signs]
  | succ k ih =>
    rw [signs,List.ofFn_succ,eval_cons,ket,Source.phase_basis,Fin.prod_univ_succ]
    have e := ih (fun i => w i.succ)
    rw [signs] at e
    cases h : x (w 0) <;> simpa [sign,ket] using e

theorem Tests.basis (z : Tests m c k) (room : m+c ≤ q) (fit : m ≤ q) (x : Bits m) :
    eval (z.word room) (ket (Source.pad fit x)) =
      (∏ i, sign (z.tape.values x (z.out i))) • ket (Source.pad fit x) := by
  have e := (z.tape.compute_correct room x (Source.pad fit x) (Source.pad_wire fit x)
    (fun i lo _ => Source.pad_outside fit x i lo)).1
  rw [word,eval_append,eval_append,ket,eval_lower_basis,signs_basis]
  simp only [e,eval_reverse,map_smul,ket,← eval_lower_basis,
    LinearIsometryEquiv.symm_apply_apply]

def tapeCode (fit : m ≤ q) (b : T × (Fin k → Ω) ↪ Bits m) : T × (Fin k → Ω) ↪ Bits q :=
  b.trans ⟨Source.pad fit,Source.pad_inj fit⟩

variable [Fintype T] [Fintype Ω] [LinearOrder Ω]

/-- Apply the phase to an arbitrary entangled joint signal, including
inputs with flags already set. -/
theorem Tests.run (z : Tests m c k) (room : m+c ≤ q) (fit : m ≤ q)
    (b : T × (Fin k → Ω) ↪ Bits m) (s : Ω → Bool)
    (spec : ∀ t x i, z.tape.values (b (t,x)) (z.out i) = s (x i)) :
    Runs (Code.encode (tapeCode fit b)) (Code.encode (tapeCode fit b))
      (z.word room) (Matrix.diagonal (fun y => sign (s y))) 0 := by
  intro v
  rw [zero_mul,dist_le_zero]
  apply from_columns
  intro t x
  rw [Fintype.sum_eq_single x]
  · simp only [tensor,Matrix.of_apply,Matrix.diagonal_apply_eq]
    exact (z.basis room fit (b (t,x))).trans (by simp only [spec]; rfl)
  · intro y ne
    obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
    have hz : tensor k (Matrix.diagonal (fun y => sign (s y))) y x = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ i) (Matrix.diagonal_apply_ne _ hi)
    rw [hz,zero_smul]

variable [Fintype X] (f : X ↪ Ω)

def fires (f : X ↪ Ω) (neg : Bool) (a : Ω) : Bool :=
  if a ∈ Set.range f then neg else !neg

def paddedFires (f : X ↪ Ω) (neg : Bool) (x : Alphabet N Ω) : Bool :=
  Sum.elim (fun _ => false) (fires f neg) (ofLex x)

omit [Fintype Ω] in
private theorem kernel (i j : Ω) :
    (atLabel f * (atLabel f)ᴴ) i j =
      if i = j ∧ i ∈ Set.range f then 1 else 0 := by
  rw [Matrix.mul_apply]
  by_cases live : i ∈ Set.range f
  · obtain ⟨a,rfl⟩ := live
    rw [Fintype.sum_eq_single a]
    · simp [atLabel,Matrix.conjTranspose_apply,apply_ite star,eq_comm]
    · intro b ne
      simp [atLabel,f.injective.ne (Ne.symm ne)]
  · have ne (i' : X) : i ≠ f i' := fun e => live ⟨i',e.symm⟩
    simp [atLabel,ne,live]

omit [Fintype Ω] in
theorem source_mask (neg : Bool) :
    Matrix.diagonal (fun y => sign (fires f neg y)) =
      if neg then -mark (atLabel f) else mark (atLabel f) := by
  ext i j
  by_cases e : i = j
  · subst j
    cases neg <;> by_cases h : i ∈ Set.range f <;>
      simp only [sign,fires,Matrix.diagonal_apply,mark,Matrix.one_apply,kernel,h,
        Matrix.add_apply,Matrix.sub_apply,Matrix.neg_apply,↓reduceIte,and_self,and_false] <;>
      norm_num
    all_goals
      rw [kernel f i i]
      simp only [*,and_self,and_false,↓reduceIte]
      norm_num
  · cases neg <;> simp [mark,kernel,e]

omit [Fintype Ω] in
theorem padded_mask (N : ℕ) (neg : Bool) :
    Matrix.diagonal (fun y : Alphabet N Ω => sign (paddedFires f neg y)) =
      extend N (if neg then -mark (atLabel f) else mark (atLabel f)) := by
  rw [← source_mask]
  ext i j
  obtain ⟨a|a,rfl⟩ := toLex.surjective i <;> obtain ⟨b|b,rfl⟩ := toLex.surjective j <;>
    simp [extend,Matrix.diagonal_apply,Matrix.one_apply,paddedFires,sign]
  by_cases e : a = b <;> simp [e]

theorem Tests.padded (z : Tests m c k) (room : m+c ≤ q) (fit : m ≤ q)
    (b : T × (Fin k → Alphabet N Ω) ↪ Bits m) (neg : Bool)
    (spec : ∀ t x i, z.tape.values (b (t,x)) (z.out i) = paddedFires f neg (x i)) :
    Runs (Code.encode (tapeCode fit b)) (Code.encode (tapeCode fit b))
      (z.word room) (extend N (if neg then -mark (atLabel f) else mark (atLabel f))) 0 := by
  rw [← padded_mask]
  exact z.run room fit b _ spec

end
end Fourier.Staircase.Particle
