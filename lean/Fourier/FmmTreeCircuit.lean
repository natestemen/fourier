import Fourier.FmmTreeTable

/-!
# Compiled sparse weighted sampling

The ports expose the left and parent sums from the shared prefix table.
Each level is an actual probability word placed on one of the data bits.
All m levels reuse the same tape. Both the clean-state amplitudes and
a global operator bound on the Clifford+T word are certified.
-/

namespace Fourier.Fmm.Tree
open FiniteExterior Real CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Rotation CliffordT.Synthesis CliffordT.Digit

structure Lookup (a : Plan) (n m k : ℕ) where
  table : Fin m → Program n k
  enable : Fin m → Fin (n+k)
  left : Fin m → Word (2*a.R) (n+k)
  parent : Fin m → Word (2*a.R) (n+k)

namespace Lookup
variable {a : Plan} {n m k : ℕ} {Z : Type*} [Fintype Z] (q : Lookup a n m k)
  {T : Tree n m Z} {b : Table a T}

structure Valid (b : Table a T) : Prop where
  active : ∀ i x, (q.table i).values x (q.enable i) = true
  first : ∀ i x, read (q.table i) (q.left i) x = b.first i x
  total : ∀ i x, read (q.table i) (q.parent i) x = b.total i x

def work (a : Plan) (k : ℕ) := tapeSize k a.R a.b
def levelPrice (a : Plan) (K : Routine) (k : ℕ) :=
  30*(k + 2100*(a.R+a.b+1)^2) + (a.b+1)*(2*K.price a.s+2)

def level (K : Routine) (wire : Fin m ↪ Fin n) (i : Fin m) : Circuit (n+work a k+1) :=
  place (wiring (work a k) (wire i)).toEmbedding
    (Probability.compile K (q.table i) (q.enable i) (q.left i) (q.parent i) a.b a.s)

def circuit (K : Routine) (wire : Fin m ↪ Fin n) :=
  flatten (q.level K wire) (List.finRange m)

theorem workspace : work a k ≤ k+2100*(a.R+a.b+1)^2 := tape_bound _ _ _

noncomputable section
variable (T : Tree n m Z)

def goal (i : Fin m) : Unitary (n+work a k+1) :=
  exchanged (work a k) (T.wire i)
    (Fmm.Gate.reference a (q.table i) (q.enable i) (q.left i) (q.parent i) (T.theta i))

def sampler := product (q.goal T) (List.finRange m)

theorem recurrence (i : Fin m) (ψ : State (n+work a k+1)) (x : Bits n) (z : Bool) :
    sample (work a k) (q.goal T i ψ) x z =
      (cos (T.theta i x):ℂ)*sample (work a k) ψ x z +
      (sin (T.theta i x):ℂ) *
        (if x (T.wire i) then sample (work a k) ψ (flip (T.wire i) x) z
          else -sample (work a k) ψ (flip (T.wire i) x) z) := by
  have e := Fmm.Gate.reference_pair a (q.table i) (q.enable i)
    (q.left i) (q.parent i) (T.theta i)
  have h := exchange_row _ (T.wire i) _ _ e ψ x z
  rw [T.theta_update] at h
  exact h

def suffix (r : ℕ) := product (q.goal T) ((List.finRange m).drop r)

theorem next (i : Fin m) :
    q.suffix T i.val = (q.suffix T (i.val+1)).trans (q.goal T i) := by
  have h : i.val < (List.finRange m).length := by simp
  have e : (List.finRange m)[i.val] = i := by rw [List.getElem_finRange]; rfl
  rw [suffix,suffix,List.drop_eq_getElem_cons h,e,product]

theorem last (ψ : State (n+work a k+1)) : q.suffix T m ψ = ψ := by
  rw [suffix,List.drop_eq_nil_of_le (by simp),product]
  rfl

variable (ψ : State (n+work a k+1)) (z : Bool) (F : Bits n → ℂ)
  (independent : ∀ x i, F (flip (T.wire i) x) = F x)
  (start : ∀ x, sample (work a k) ψ x z = (T.initial x:ℂ) * F x)

include independent start in
theorem stage (r : ℕ) (hr : r ≤ m) (x : Bits n) :
    sample (work a k) (q.suffix T r ψ) x z = (T.amplitude r x:ℂ)*F x := by
  induction hr using Nat.decreasingInduction generalizing x with
  | self => rw [last,start,T.start]
  | of_succ r hr ih =>
    let i : Fin m := ⟨r,hr⟩
    change sample _ (q.suffix T i.val ψ) x z = _
    rw [next,LinearIsometryEquiv.trans_apply,recurrence,ih,ih,independent]
    exact T.telescope i x (F x)

include independent start in
theorem prepared (x : Bits n) :
    sample (work a k) (q.sampler T ψ) x z = (T.amplitude 0 x:ℂ)*F x := by
  have h := q.stage T ψ z F independent start 0 (Nat.zero_le _) x
  rw [suffix,List.drop_zero] at h
  exact h

include independent start in
theorem occupied (x : Bits n) (u : Z) (e : x ∘ T.wire = T.label u) :
    sample (work a k) (q.sampler T ψ) x z =
      ((Packet.sample (T.weight x) u + Packet.miss (T.weight x)*T.initial x:ℝ):ℂ)*F x := by
  rw [q.prepared T ψ z F independent start,T.finish x u e]

include independent start in
theorem absent (x : Bits n) (e : ∀ u, x ∘ T.wire ≠ T.label u) :
    sample (work a k) (q.sampler T ψ) x z =
      ((Packet.miss (T.weight x)*T.initial x:ℝ):ℂ)*F x := by
  rw [q.prepared T ψ z F independent start,T.outside x e]

variable {T : Tree n m Z} {b : Table a T} {q : Lookup a n m k}

theorem Valid.level (h : q.Valid b) (K : Routine) (i : Fin m) :
    Block n (work a k) (q.level K T.wire i) (q.goal T i)
      (Fmm.Gate.allowance a) (levelPrice a K k) := by
  apply Block.placeAt
  apply Fmm.Gate.compiled
  intro x
  rw [physical,h.active,h.first,h.total]
  exact b.close i x

theorem Valid.compiled (h : q.Valid b) (K : Routine) :
    Block n (work a k) (q.circuit K T.wire) (q.sampler T)
      ((m:ℝ)*Fmm.Gate.allowance a) (m*levelPrice a K k) := by
  have e := collect (h.level K) (List.finRange m)
  rw [List.length_finRange] at e
  exact e

end
end Lookup
end Fourier.Fmm.Tree
