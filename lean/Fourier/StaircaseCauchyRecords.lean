import Fourier.StaircaseCauchyDeck

/-!
# Rank records and the retained classical input

The index in each gather table is a plain rank in one of two bands.
It is independent of the coordinate order in the mass computation.
Padded records carry a zero XOR word and may have arbitrary keys.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck

def positions {I J : Type} [Fintype I] [Fintype J] [LinearOrder I] [LinearOrder J]
    {N : ℕ} (fit : Fintype.card I+Fintype.card J ≤ N) : I ⊕ J ↪ Fin N :=
  let e := (Equiv.sumCongr (Particle.Tagged.indices (X := I) rfl)
    (Particle.Tagged.indices (X := J) rfl)).trans finSumFinEquiv
  ⟨fun i => (e i).castLE fit,fun _ _ eq => e.injective (Fin.castLE_inj.mp eq)⟩

def array {I : Type} {n N : ℕ} (pair : (I ⊕ I) ↪ Bits n) (p : I ⊕ I ↪ Fin N)
    (difference : Bool) : Fin N → Bits n :=
  Function.extend p (fun i => if difference then Exchange.delta pair (pair i) else pair i)
    (fun _ _ => false)

variable {a : Plan}
abbrev Contents (a : Plan) := Bool → Bool → Fin (slots a) → LaneBits a

def pack (F : Contents a) : Bits (rankBits a) :=
  (Sum.elim id (fun p => F p.1 p.2.1 p.2.2.1 p.2.2.2)) ∘ (label a).symm

theorem pack_at (F : Contents a) (i : Label a) :
    pack F (label a i) = Sum.elim id (fun p => F p.1 p.2.1 p.2.2.1 p.2.2.2) i := by
  simp [pack]

theorem mounted (F : Contents a) (y : Bits (massBits a)) (right : Bool)
    {I : Type} (pair : (I ⊕ I) ↪ LaneBits a) (pos : I ⊕ I ↪ Fin (slots a))
    (eq : F right = array pair pos) :
    (machine a (Fin.append (pack F) y)).Mounted (table a right) pair := by
  refine ⟨⟨pos,?_⟩,asks a _ _⟩
  intro t z
  have e (i : Label a) := (read a (pack F) y t z i).trans (pack_at F i)
  refine ⟨e (.inl false),e (.inl true),?_,?_,?_⟩
  · intro i
    funext j
    refine (e (.inr (right,false,pos i,j))).trans ?_
    change F right false (pos i) j = _
    rw [eq,array,pos.injective.extend_apply]
    rfl
  · intro i
    funext j
    refine (e (.inr (right,true,pos i,j))).trans ?_
    change F right true (pos i) j = _
    rw [eq,array,pos.injective.extend_apply]
    rfl
  · intro l off
    funext j
    refine (e (.inr (right,true,l,j))).trans ?_
    change F right true l j = false
    rw [eq,array,Function.extend_apply' _ _ _ off]

variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

include S in
theorem mass_room : Fintype.card X + Fintype.card Y ≤ 2^Shared.height (guarded a) := by
  have h := (Shared.capacity (guarded a)).1
  have e : Fintype.card X ≤ (guarded a).K := S.cap.trans a.covered
  have := S.card
  omega

include S in
theorem rank_room : Fintype.card X + Fintype.card X ≤ slots a := by
  have h := mass_room S
  have c := (Shared.capacity (guarded a)).1
  have e : Fintype.card X ≤ (guarded a).K := S.cap.trans a.covered
  rw [slots,height,LaunchCost.h,pow_succ]
  omega

def massOrder := positions (mass_room S)
def massInput : Bits (massBits a) :=
  Physical.state (guarded a) (Cauchy.raw (Star.guardedData S) (massOrder S)) (fun _ _ => false)
def massOutput := image (Star.guardedData S) (massOrder S)

variable [LinearOrder (Option Y)]

def records : Contents a := fun right => if right then
  array (Star.pair S.cap (Star.same S) true (Star.guardedData S).colLabel)
    (positions (by rw [Star.same S]; exact rank_room S))
  else array (Star.pair S.cap (I := X) rfl false (Star.guardedData S).rowLabel)
    (positions (rank_room S))

def initial : Bits (size a) := Fin.append (pack (records S)) (massInput S)
def prepared : Bits (size a) := Fin.append (pack (records S)) (massOutput S)

theorem mount_right :
    (machine a (prepared S)).Mounted (table a true)
      (Star.pair S.cap (Star.same S) true (Star.guardedData S).colLabel) :=
  mounted (records S) _ true _ (positions (by rw [Star.same S]; exact rank_room S)) rfl

theorem mount_left :
    (machine a (prepared S)).Mounted (table a false)
      (Star.pair S.cap (I := X) rfl false (Star.guardedData S).rowLabel) :=
  mounted (records S) _ false _ (positions (rank_room S)) rfl

theorem mass_held (t : Particle.Seeds a) (z : Carrier.Cells a) :
    (machine a (prepared S)).E.encode (t,z) ∘ massLoc a =
      image (Star.guardedData S) (massOrder S) :=
  held a _ _ t z

end Deck
end Fourier.Staircase.Cauchy
