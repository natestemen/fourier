import Fourier.StaircaseActiveProfiles

/-!
# Local shapes shared by all live sectors

The family parameter can contain spectator data and the choice of
site. Neither changes the public shape format or the one program
acting on the family. The compiler receives the cut and the canonical
convention for the two independent profile lists.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

structure Setup (m : ℕ) (a : Plan) (u : ℕ) where
  pos : 0 < ambient m
  size : ambient m ≤ m
  depth : 0 < a.d
  digits : sizeBits m ≤ a.d
  space : m+2 < 2^a.d
  slots : 0 < a.K-1
  bound : a.K ≤ 3*ambient m
  library : Library (6*ambient m) a.d u
  data : YoungDiagram → Runs.ListAt a
  normal : ∀ D, D.card ≤ m → Runs.Move.Normal D (data D)

variable {α : Type} {m u n : ℕ} {a : Plan}

namespace Setup
variable (B : Setup m a u)

def input (x : α → Bits n) (nz : 0 < n) : Input α :=
  ⟨n,a.d,6*ambient m,u,x,nz,B.depth,B.library⟩

theorem room (x : α → Bits n) (nz : 0 < n) : Room (B.input x nz) m :=
  ⟨B.digits,B.space,by change ambient m + ambient m ≤ 6*ambient m;omega,B.size,B.pos⟩

include B
theorem more : (a.K-1)+1 ≤ 6*ambient m := by
  have := B.bound
  have := a.positive
  omega

theorem capacity : 2^a.height ≤ 6*ambient m := by
  have := B.bound
  exact (a.overhead : 2^a.height ≤ 2*a.K).trans (by omega)

end Setup

structure Layer (α : Type) (m : ℕ) (a : Plan) where
  sign : α → Strip.Orientation
  prior : α → YoungDiagram
  mid : α → YoungDiagram
  later : α → YoungDiagram
  priorFit : ∀ z, (prior z).card ≤ m
  midFit : ∀ z, (mid z).card ≤ m
  laterFit : ∀ z, (later z).card ≤ m
  legal : ∀ z, Compatible (orient (sign z) (prior z)) (orient (sign z) (later z))
  leftCap : ∀ z, Fintype.card (WithTop (window (legal z)).Y) ≤ 2^a.height
  rightCap : ∀ z, Fintype.card (window (legal z)).X ≤ 2^a.height
  hit : α → Bool
  mask : α → Bits (2^a.height)

namespace Layer
variable (F : Layer α m a) (B : Setup m a u)

def R (z : α) := orient (F.sign z) (F.prior z)
def S (z : α) := orient (F.sign z) (F.later z)
def M (z : α) := orient (F.sign z) (F.mid z)

theorem rBound (z : α) : (F.R z).card ≤ m := (orient_card _ _).trans_le (F.priorFit z)
theorem sBound (z : α) : (F.S z).card ≤ m := (orient_card _ _).trans_le (F.laterFit z)
theorem mBound (z : α) : (F.M z).card ≤ m := (orient_card _ _).trans_le (F.midFit z)

def left (z : α) := Ordered.line (column (F.legal z)) (2^a.height)
def right (z : α) := Ordered.line (row (F.legal z)) (2^a.height)

structure Valley : Prop where
  horizontal : ∀ z, Horizontal (F.M z) (F.S z)
  write : ∀ z, F.mask z = columnRule (F.R z) (F.M z) (F.hit z) ∘ F.left z
  read : ∀ z i, (F.M z).rowLen i = (F.R z).rowLen i -
    (if (F.S z).rowLen i < (F.R z).rowLen i then 1 else amount (F.left z) (F.mask z) (i+2))
  bit : ∀ z, amount (F.left z) (F.mask z) 1 = (F.hit z).toNat

structure Peak : Prop where
  horizontal : ∀ z, Horizontal (F.R z) (F.M z)
  write : ∀ z, F.mask z = rowRule (F.S z) (F.M z) ∘ F.right z
  read : ∀ z i, (F.M z).rowLen i = (F.S z).rowLen i +
    (if (F.S z).rowLen i < (F.R z).rowLen i then 1 else amount (F.right z) (F.mask z) (i+1))
  bit : ∀ z, F.hit z = false

def header (z : α) : Bits (side m) :=
  Fin.cons (α := fun _ => Bool) (Port.vertical (F.sign z))
    (Fin.append (shape m (F.prior z)) (shape m (F.later z)))

def body (z : α) := field m (F.hit z) (F.mid z)

def banks (z : α) := Runs.input a (Port.vertical (F.sign z)) (F.R z) (F.S z)
  (B.data (F.R z)) (B.data (F.S z))

def ready (z : α) := packet a (2*m) B.depth (F.banks B z) (F.mask z)

def outer (z : α) := Fin.append (F.header z) (F.body z)
def inner (z : α) := Fin.append (F.header z) (F.ready B z)

def front := B.input F.outer (Nat.add_pos_left (Nat.succ_pos _) _)
def back := B.input (F.inner B) (Nat.add_pos_left (Nat.succ_pos _) _)

theorem reads (y : α → Bits n) :
    Reads (fun z => Fin.append (F.header z) (y z)) F.header ∧
      Reads (fun z => Fin.append (F.header z) (y z)) y := by
  exact ⟨fun i => ⟨i.castAdd _,fun z => Fin.append_left _ _ _⟩,
    fun i => ⟨Fin.natAdd _ i,fun z => Fin.append_right _ _ _⟩⟩

end Layer
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
