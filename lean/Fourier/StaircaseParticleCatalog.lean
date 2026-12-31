import Fourier.StaircaseParticleJoint

/-!
# One installed catalog for both launch stages

The same mass records control the prefix tree and the final signed
ratio. The geometry is absent from the gate list. The launch charge
is stated in the caller's K and D, including all six guard bits.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Tagged
open FiniteExterior CliffordT CliffordT.Synthesis Exterior Exterior.Batch
open Fmm.Rect Fmm.Shared Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel)
variable {a : Plan} {q t m n : ℕ} {Y : Type} [Fintype Y] [LinearOrder Y]
    {fit : data a ≤ q} {cap : t ≤ a.K}
    {f : Y ↪ Lane a t} {target : Matrix (Lane a t) Y ℂ}

theorem requests (a : Plan) : 2^a.height ≤ 2^h (guarded a) := by
  have e := (capacity (guarded a)).1
  change (guarded a).K ≤ 2^(height (guarded a)+1)
  rw [pow_succ]
  omega

def extraWires (a : Plan) := 10^9*(guarded a).K*(guarded a).D^4

variable (K : Routine) (C : Fmm.Catalog (guarded a) m 0 (height (guarded a)))
    (E : LaneMap (Seeds a) n m (2^a.height))
    (r : Route n a.d (g (guarded a))) (side : Bool)
    (sel : Fmm.Offer.Selection n a.d (g (guarded a)))
    (enough : m + extraWires a ≤ q)

def requestLayer := C.layer E r side (requests a)
def requestRack := C.rack E sel

include K E r side in
theorem prefixSpace :
    Layer.wires (guarded a) m (C.batch.size (2^h (guarded a))) (2^a.height)
      (h (guarded a)) (g (guarded a)) ≤ m + extraWires a :=
  (Ratio.sampler (guarded a) K (requestLayer C E r side) E r
    (catalog C) (requests a)).2

include K in
theorem flagSpace :
    Offer.wires (guarded a) (requestRack C E sel) (Fmm.Catalog.request (requests a)) ≤
      m + extraWires a :=
  (Offer.bounds (guarded a) K E (requestRack C E sel) (Fmm.Catalog.request (requests a))
    sel (catalog C)).2

def catalogWord (pre post : Circuit q) :=
  joint K (requestLayer C E r side) E r (requestRack C E sel)
    (Fmm.Catalog.request (requests a)) sel
    ((prefixSpace K C E r side).trans enough) ((flagSpace K C E sel).trans enough)
    pre post

def dictionary (s : Seeds a) :=
  (requestLayer C E r side).bank.dictionary (E.encode (s,fun _ _ => false))

def catalogMatrix :=
  passMatrix (guarded a) (requestLayer C E r side) r (dictionary C E r side) sel
    (fun s => (requestRack C E sel).rows.dictionary (E.encode (s,fun _ _ => false)))
    (fun s => (requestRack C E sel).cols.dictionary (E.encode (s,fun _ _ => false)))

set_option maxHeartbeats 800000 in
theorem catalog_rounded {pre post : Circuit q} {U : Op (Lane a t)}
    {B H : Matrix (Bits n) (Both a t) ℂ}
    (hu : Uᴴ * U = 1) (hb : Bᴴ * B = 1)
    (enter : Runs (view fit cap) (common E ((Nat.le_add_right _ _).trans enough)) pre B 0)
    (leave : Runs (view fit cap) (common E ((Nat.le_add_right _ _).trans enough)) post H 0)
    (fixed : ∀ s z, C.Fixed (E.encode (s,z)) (E.encode (s,fun _ _ => false)))
    (lane : ∀ s, catalogMatrix C E r side sel s * B = H * Padding.extend (2^a.height) U)
    (clean : ∀ x, dist ((U * atLabel f).toEuclideanLin x) (target.toEuclideanLin x) ≤
      arithmetic a * ‖x‖) :
    Rounded fit cap (catalogWord K C E r side sel enough pre post) f target :=
  joint_rounded K _ _ _ _ _ _ _ _ _ _ _ _ hu hb enter leave
    (Fmm.Catalog.represents (C := C) E r side (requests a) fixed)
    (C.offer E sel (requests a) fixed) lane clean

theorem guarded_cost (a : Plan) (j : ℕ) :
    (guarded a).K*(guarded a).D^j ≤ 2*16^j*a.K*a.D^j := by
  have h : (guarded a).K ≤ 2*a.K := a.overhead
  exact (Nat.mul_le_mul h (Nat.pow_le_pow_left (final_depth a) j)).trans_eq
    (by rw [mul_pow]; ring)

theorem scratch_price (a : Plan) : extraWires a ≤ (10^9*2*16^4)*a.K*a.D^4 := by
  rw [extraWires,mul_assoc (10^9)]
  exact (Nat.mul_le_mul_left _ (guarded_cost a 4)).trans_eq (by ring)

set_option maxHeartbeats 800000 in
theorem catalog_price (pre post : Circuit q) :
    (catalogWord K C E r side sel enough pre post).length ≤
      pre.length + (4*10^11*16^6)*(K.factor+1)*a.K*a.D^6 + post.length := by
  have sw := (prefixSpace K C E r side).trans enough
  have fw := (flagSpace K C E sel).trans enough
  have e := (pass_budget (guarded a) K (requestLayer C E r side) E r
    (requestRack C E sel) (Fmm.Catalog.request (requests a)) sel
    (catalog C) (catalog C)).2.2 sw fw
  rw [catalogWord,joint,List.length_append,List.length_append,reverse_length]
  apply Nat.add_le_add_right
  apply Nat.add_le_add_left
  refine e.trans ?_
  rw [mul_assoc (2*10^11*(K.factor+1))]
  exact (Nat.mul_le_mul_left _ (guarded_cost a 6)).trans_eq (by ring)

/-- The bound used by `Tagged.price` for either direction. -/
theorem launch_bound {pre post : Circuit q} {M : ℕ}
    (adapters : pre.length + post.length ≤ M*a.K*a.D^6) :
    (catalogWord K C E r side sel enough pre post).length ≤
      (M + (4*10^11*16^6)*(K.factor+1))*a.K*a.D^6 := by
  apply (catalog_price K C E r side sel enough pre post).trans
  linarith only [adapters]

open Fmm.Integer.MassCircuit Fmm.Shared
variable {N l : ℕ} {I : Input (guarded a) N l}
    {e : Fin (wires I (height (guarded a))) ↪ Fin m}
    {x : Seeds a → Bits N}

theorem installed (one : ∀ s, I.tape.values (x s) I.one = true)
    (zero : ∀ s, I.tape.values (x s) I.z = false)
    (same : ∀ s z, E.encode (s,z) ∘ e = ready I (height (guarded a)) (x s)) :
    ∀ s z, (fields I (height (guarded a)) e).Fixed (E.encode (s,z))
      (E.encode (s,fun _ _ => false)) :=
  fun s z => Fmm.Catalog.same_install (one s) (zero s) (same s z) (same s _)

open Fmm.Integer

def massWord (a : Plan) := MassCircuit.install (Physical.src (guarded a)) (height (guarded a))

/-- Keep the full mass computation live while reusing launch scratch.
The counts include the installation list and its literal adjoint. -/
theorem retained (a : Plan) :
    Physical.wires (guarded a) + extraWires a ≤
      (2*10^21*16^5 + 2*10^9*16^4)*a.K*a.D^5 ∧
    (massWord a).length + (reverse (massWord a)).length ≤
      (4*10^24*16^6)*a.K*a.D^6 := by
  obtain ⟨hw,hf,hr⟩ := Fmm.LaunchCost.install (guarded a)
  constructor
  · have grow := Nat.mul_le_mul_left a.K
      (Nat.pow_le_pow_right a.size_pos (by decide : 4 ≤ 5))
    linarith only [hw,guarded_cost a 5,scratch_price a,grow]
  · exact (Nat.add_le_add hf hr).trans (by linarith only [guarded_cost a 6])

/-- Even if the mass table is installed and erased inside *every* launch,
both lists fit the one-pass budget. The layout adapters are still charged
separately. The terminal occurrence runs backwards inside `catalogWord`. -/
theorem reloading_bound {pre post : Circuit q} {M : ℕ}
    (loc : Fin (Physical.wires (guarded a)) ↪ Fin q)
    (adapters : pre.length + post.length ≤ M*a.K*a.D^6) :
    (catalogWord K C E r side sel enough
      (pre ++ place loc (massWord a)) (post ++ place loc (massWord a))).length ≤
      ((M + 4*10^24*16^6) + (4*10^11*16^6)*(K.factor+1))*a.K*a.D^6 := by
  apply launch_bound
  rw [List.length_append,List.length_append,place_length]
  have bill := (retained a).2
  rw [reverse_length] at bill
  rw [add_add_add_comm,add_mul,add_mul]
  exact Nat.add_le_add adapters bill

end Fourier.Staircase.Particle.Tagged
