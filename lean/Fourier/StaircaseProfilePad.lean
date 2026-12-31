import Fourier.StaircaseProfileExpand

/-!
# Fitting several local pulse widths into one common register
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT Cauchy.Control

variable {q r Q : ℕ}
abbrev ket (x : Bits q) := EuclideanSpace.basisFun _ ℂ x

namespace Pulse
def expand (r : ℕ) (P : Pulse q) : Pulse (q+r) where
  gates := place (front q r) P.gates
  exactOp := Expand.ideal r P.exactOp
  err := P.err
  nonneg := P.nonneg
  close := Expand.keep _ _ P.nonneg P.close

def widen (e : q+r = Q) (P : Pulse q) : Pulse Q :=
  e ▸ P.expand r

def room (fit : q ≤ Q) (P : Pulse q) := P.widen (Nat.add_sub_of_le fit)

@[simp] theorem length_widen (e : q+r = Q) (P : Pulse q) :
    (P.widen e).gates.length = P.gates.length := by
  subst Q
  exact place_length _ _

@[simp] theorem err_widen (e : q+r = Q) (P : Pulse q) :
    (P.widen e).err = P.err := by subst Q;rfl

@[simp] theorem length_room (fit : q ≤ Q) (P : Pulse q) :
    (P.room fit).gates.length = P.gates.length := length_widen _ _

@[simp] theorem err_room (fit : q ≤ Q) (P : Pulse q) :
    (P.room fit).err = P.err := err_widen _ _
end Pulse

def append (e : q+r = Q) (v : Bits r) : Bits q ↪ Bits Q := e ▸ attach v q

def keep (e : q+r = Q) (v : Bits r) : State q →ₗᵢ[ℂ] State Q := Code.encode (append e v)

theorem keep_basis (e : q+r = Q) (v : Bits r) (x : Bits q) : keep e v (ket x) = ket (append e v x) :=
  Code.basis _ _

theorem keep_at (e : q+r = Q) (v : Bits r) (P : Pulse q) (x : State q) :
    (P.widen e).exactOp (keep e v x) = keep e v (P.exactOp x) := by
  subst Q
  exact Expand.apply_embed _ _ _

def padded (fit : q ≤ Q) (v : Bits (Q-q)) := keep (Nat.add_sub_of_le fit) v

theorem padded_at (fit : q ≤ Q) (v : Bits (Q-q)) (P : Pulse q) (x : State q) :
    (P.room fit).exactOp (padded fit v x) = padded fit v (P.exactOp x) :=
  keep_at _ _ _ _

end Fourier.Staircase.Profile
