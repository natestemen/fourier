import Fourier.BatchLoad

/-!
# A level of simultaneous controlled rotations

The parameter r is one shared arithmetic workspace. A single
lookup precedes all the lane rotations and is undone only once.
The reference matrix acts on the whole lane alphabet, including
invalid data and inputs with the target bit already set.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT CliffordT.Rotation
variable {m n r k P : ℕ} {T : Type} [Fintype T]
    (J : T × (Fin k → Bits n) ↪ Bits m) (w : Fin k ↪ Fin m)
    (u : Fin n) (θ : Bits n → ℝ) (V : Fin k → Unitary (m+r+1))
    (α : Fin k → Bits m → ℝ)

structure Aligned : Prop where
  wire : ∀ t x i, J (t,x) (w i) = x i u
  flip_at : ∀ t x i, J (t, Function.update x i (flip u (x i))) = flip (w i) (J (t,x))
  angle : ∀ t x i, α i (Function.update (J (t,x)) (w i) false) = θ (x i)

def placed (i : Fin k) := Digit.exchanged r (w i) (V i)

def sequence (w : Fin k ↪ Fin m) (gs : Fin k → Circuit (m+r+1)) :=
  Digit.flatten (fun i => place (Digit.wiring r (w i)).toEmbedding (gs i))
    (List.finRange k).reverse

variable {V α} {gs : Fin k → Circuit (m+r+1)} {ε : ℝ}
    (ok : ∀ i, Digit.Block m r (gs i) (V i) ε P)
    (rule : ∀ i y ψ, pair (fresh r y) (V i ψ) = rot (α i y) (pair (fresh r y) ψ))
    (a : Aligned J w u θ α)

include ok rule a in
omit [Fintype T] in
theorem step (t : T) (x : Fin k → Bits n) (i : Fin k) :
    placed w V i (ket (raised r J (t,x))) =
      ∑ y, coin u θ y (x i) • ket (raised r J (t,Function.update x i y)) := by
  rw [coin_sum u θ (x i) (fun y => ket (raised r J (t,Function.update x i y))),
    Function.update_eq_self,raised_ket,raised_ket,placed,
    turned _ _ _ (ok i).exactClean (rule i),a.angle,a.wire,a.flip_at]

include ok in
theorem collected : Digit.Block m r (sequence w gs)
    (Digit.product (placed w V) (List.finRange k).reverse) ((k:ℝ)*ε) (k*P) := by
  simpa only [List.length_reverse,List.length_finRange] using
    Digit.collect (fun i => (ok i).placeAt (w i)) (List.finRange k).reverse

private abbrev ordered {ι : Type} [DecidableEq ι] (o : LinearOrder ι) : LinearOrder ι :=
  { o with
    toDecidableEq := inferInstance
    compare_eq_compareOfLessAndEq := by
      intro x y
      refine (o.compare_eq_compareOfLessAndEq x y).trans ?_
      unfold compareOfLessAndEq
      congr 2 }

scoped instance laneOrder (n : ℕ) : LinearOrder (Bits n) :=
  ordered (LinearOrder.lift' (Fintype.equivFin (Bits n)) (Fintype.equivFin (Bits n)).injective)

include ok rule a in
theorem level {I : T × (Fin k → Bits n) ↪ Bits m} {G : Circuit m}
    (load_ok : ∀ x, eval G (ket (I x)) = ket (J x)) :
    Runs (Code.encode (raised r I)) (Code.encode (raised r I))
      (surround r G (sequence w gs)) (coin u θ) (k*ε) ∧
    (surround r G (sequence w gs)).length ≤ 2*G.length + k*P := by
  have z := collected w ok
  constructor
  · intro x
    rw [through r load_ok,← all_lanes (coin u θ) (placed w V) (step J w u θ ok rule a)]
    rw [dist_eq_norm_sub]
    have h := ContinuousLinearMap.le_of_opNorm_le _ z.error (Code.encode (raised r J) x)
    rw [LinearIsometry.norm_map] at h
    exact h
  · rw [surround_length]
    exact Nat.add_le_add_left z.price _

end Fourier.Exterior.Batch
