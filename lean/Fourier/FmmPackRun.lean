import Fourier.FmmSourceTape

/-!
# From generated headers and powers to exact signed answers

Record assembly uses only wire references. The primary and secondary
keys are the high and low portions of the first field respectively.
No arithmetic or extra marking pass is required at this interface.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k w l m : ℕ} {S : Strict a X Y} (p : Positions S h)
  (b : Band a.d) (r : Fin (a.p+1))

structure Pair (head : Fin (a.d+4+1) → Fin w) (data : Fin m → Fin w)
    (v : ℕ → Bits w) : Prop where
  left : ∀ i < 2^h, Frame.key head (v i) = 2*(b.sourceKey (p.point i):ℤ)
  right : ∀ i < 2^h, Frame.key head (v (2^h+i)) = 1+2*(b.requestKey (p.point i):ℤ)
  weight : ∀ i < 2^h, (Frame.payload data (v i):ℤ) ≡
    p.charge i * b.localOffset (p.point i)^r.val [ZMOD 2^m]
  zero : ∀ i < 2^h, Frame.payload data (v (2^h+i)) = 0

theorem Pair.packed {head : Fin (a.d+4+1) → Fin w} {data : Fin (a.W+1+1) → Fin w}
    {v : ℕ → Bits w} (A : Pair p b r head data v) : Packed p b r head data v := by
  have el (i : ℕ) (hi : i < 2^h) :
      Frame.requested head (v i) = false ∧ Frame.primary head (v i) = b.sourceKey (p.point i) := by
    have t := A.left i hi
    rw [←Frame.packed,Comparator.rank] at t
    cases e : Frame.requested head (v i) <;> simp [e] at t ⊢ <;> omega
  have er (i : ℕ) (hi : i < 2^h) :
      Frame.requested head (v (2^h+i)) = true ∧
        Frame.primary head (v (2^h+i)) = b.requestKey (p.point i) := by
    have t := A.right i hi
    rw [←Frame.packed,Comparator.rank] at t
    cases e : Frame.requested head (v (2^h+i)) <;> simp [e] at t ⊢ <;> omega
  exact ⟨fun i hi => (el i hi).1,fun i hi => (er i hi).1,fun i hi => (el i hi).2,
    fun i hi => (er i hi).2,A.weight,A.zero⟩

theorem Pair.exact (hm : m = a.W+1+1) (head : Fin (a.d+4+1) → Fin w)
    (data : Fin m → Fin w) (f : Arithmetic.Frame n k w) (z : Fin (n+k)) (x : Bits n)
    (hz : f.tape.values x z = false) (A : Pair p b r head data (f.bits x)) (j : Fin (2^h)) :
    Signed.val (((Frame.merged head data h f z).bits x (dst j)) ∘ Fin.cast hm.symm) =
      Evaluator.moment S.x S.y a b (p.point j) r.val := by
  subst m
  have th := physical p b r head data f z x hz (A.packed p b r) j
  rw [Frame.block_answers] at th
  exact th

def tag (a : Plan) : Fin (headerWidth a) → Fin (headerWidth a + span a) :=
  Fin.castAdd (span a)
def item (a : Plan) : Fin (span a) → Fin (headerWidth a + span a) :=
  Fin.natAdd (headerWidth a)

variable (T : Ports (ℕ × Fields a) n k) (z : Fin (n+k)) (H : ℕ)

def assemble (R : ℕ) : Arithmetic.Frame n k (headerWidth a + span a) :=
  ⟨T.tape,fun i =>
    if i < 2^H then Fin.append (fun j => T.output (i,.inl (false,j)))
      (fun j => T.output (i,.inr (R,j)))
    else Fin.append (fun j => T.output (i-2^H,.inl (true,j))) (fun _ => z)⟩

theorem assembled (x : Bits n) (hz : T.tape.values x z = false)
    (has : ∀ i < 2^h, Staged p b i (fun j => T.bits x (i,j))) :
    Pair p b r (tag a) (item a) ((assemble T z h r).bits x) := by
  have eq₁ (i : ℕ) (hi : i < 2^h) :
      (assemble T z h r).bits x i ∘ tag a = fun j => T.bits x (i,.inl (false,j)) := by
    funext j
    simp [assemble,Frame.bits,tag,hi,Ports.bits]
  have eq₂ (i : ℕ) :
      (assemble T z h r).bits x (2^h+i) ∘ tag a = fun j => T.bits x (i,.inl (true,j)) := by
    funext j
    simp [assemble,Frame.bits,tag,Ports.bits]
  have eq₃ (i : ℕ) (hi : i < 2^h) :
      (assemble T z h r).bits x i ∘ item a = fun j => T.bits x (i,.inr (r,j)) := by
    funext j
    simp [assemble,Frame.bits,item,hi,Ports.bits]
  have eq₄ (i : ℕ) :
      (assemble T z h r).bits x (2^h+i) ∘ item a = fun _ => T.tape.values x z := by
    funext j
    simp [assemble,Frame.bits,item]
  constructor
  · intro i hi
    erw [Frame.key,eq₁ i hi,(has i hi).1]
    push_cast; rfl
  · intro i hi
    erw [Frame.key,eq₂,(has i hi).2.1]
    push_cast; rfl
  · intro i hi
    rw [Frame.payload,eq₃ i hi]
    exact (has i hi).2.2 r (by omega)
  · intro i _
    rw [Frame.payload,eq₄]
    exact read_zeros _ _ _ hz _

end Fourier.Fmm.Shared
