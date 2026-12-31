import Fourier.StaircaseCauchyPass

/-!
# Physical launch width and guard costs

All three loaders share the same workspace. The total scratch charge
is the maximum of the exchange, activation, sampling and acceptance
requirements. In particular it is independent of the number of
launches or occupied ranks.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis CliffordT.Boolean.Arithmetic Fmm.Shared
open Fmm.Square.Pulse (atLabel isometry)

def scratch (a : Plan) := 10^9*a.K*a.D^4

structure Machine (a : Plan) (T : Type) (n m k : ℕ) where
  C : Catalog a m 0 (height a)
  E : LaneMap T n m k
  width : n ≤ 40*a.D
  small : k ≤ 2^h a
  first : Fin k

abbrev Table (a : Plan) (n m : ℕ) := Gather.Bank m 0 (h a) n n

namespace Machine
variable {a : Plan} {T : Type} {n m k q : ℕ} (M : Machine a T n m k)
    (w : Wires a n) (right : Bool) (K : Routine) (enough : m + scratch a ≤ q)

theorem room (enough : m + scratch a ≤ q) : m ≤ q := (Nat.le_add_right _ _).trans enough

include M in
theorem rank_space : Exchange.cost 0 k (h a) n ≤ scratch a := by
  have b : n+n+1 ≤ 81*a.D := by have := M.width; have := a.size_pos; omega
  have p := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul_left 50 (LaunchCost.slots a))
    (Nat.pow_le_pow_left (depth a) 2)) b
  have r := Nat.mul_le_mul (M.small.trans (LaunchCost.slots a)) M.width
  unfold Exchange.cost scratch
  linarith only [p,r,grow a 1 4 (by decide),grow a 3 4 (by decide),Nat.zero_le (a.K*a.D^4)]

def shift (B : Table a n m) :=
  Exchange.word B (Catalog.request M.small) M.E
    ((Nat.add_le_add_left M.rank_space _).trans enough)

theorem shift_price (B : Table a n m) :
    (M.shift enough B).length ≤ 60*scratch a :=
  (Exchange.price _ _ _ _).trans (Nat.mul_le_mul_left _ M.rank_space)

theorem arm_space :
    Arm.wires (w.route right) w.run right M.C M.E M.small M.first ≤ m + scratch a := by
  let G := M.C.guard M.E (w.route right) right M.small
  have e := Arm.size (G.loader (Catalog.request M.small)) (M.E.wire w.run) M.first
  have u := (LaunchCost.guard G (LaunchCost.catalog M.C)).1
  unfold Arm.wires scratch
  have f := M.small
  change m + (Arm.table (G.loader (Catalog.request M.small)) (M.E.wire w.run) M.first).size k +
    k*1 ≤ _
  change G.work + 2^(height a+1) ≤ 10^7*a.K*a.D^4 at u
  change k ≤ 2^(height a+1) at f
  linarith only [e,u,f,Nat.zero_le G.work]

def arm := Arm.word (w.route right) w.run right M.C M.E M.small M.first
    ((M.arm_space w right).trans enough)

theorem arm_price : (M.arm w right enough).length ≤ 60*scratch a := by
  rw [arm,Arm.word,mask_price]
  have e := M.arm_space w right
  unfold Arm.wires at e
  have f := (Arm.loaded (w.route right) w.run right M.C M.E M.small M.first).price
  unfold Arm.loaded at f ⊢
  omega

include K w right in
theorem prefix_space :
    Layer.wires a m (M.C.batch.size (2^h a)) k (h a) (g a) ≤ m + scratch a :=
  (Ratio.sampler a K (M.C.layer M.E (w.route right) right M.small)
    M.E (w.route right) (LaunchCost.catalog M.C) M.small).2

include K in
theorem flag_space :
    Particle.Offer.wires a (M.C.rack M.E (w.selection right)) (Catalog.request M.small) ≤
      m + scratch a :=
  (Particle.Offer.bounds a K M.E (M.C.rack M.E (w.selection right))
    (Catalog.request M.small) (w.selection right) (LaunchCost.catalog M.C)).2

def process := w.pass M.C M.E right K M.small
  ((M.prefix_space w right K).trans enough) ((M.flag_space w right K).trans enough)

theorem process_price :
    (M.process w right K enough).length ≤ 2*10^11*(K.factor+1)*a.K*a.D^6 :=
  (Particle.pass_budget a K (M.C.layer M.E (w.route right) right M.small)
    M.E (w.route right) (M.C.rack M.E (w.selection right)) (Catalog.request M.small)
    (w.selection right) (LaunchCost.catalog M.C) (LaunchCost.catalog M.C)).2.2 _ _

end Machine
end Fourier.Staircase.Cauchy
